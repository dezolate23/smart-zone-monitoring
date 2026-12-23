"""ByteTrack: сопоставление по IoU в два прохода — сначала уверенные детекции, затем слабые.

Алгоритм — Zhang и др., «ByteTrack: Multi-Object Tracking by Associating Every Detection Box»
(ECCV 2022; авторский код опубликован под MIT). Реализация собственная, без пакета ultralytics:
  1. прогноз всех треков фильтром Калмана;
  2. уверенные детекции (≥ track_high_thresh) ↔ сопровождаемые и потерянные треки,
     стоимость 1 − IoU с учётом уверенности, порог match_thresh;
  3. слабые детекции (track_low_thresh … track_high_thresh) ↔ оставшиеся сопровождаемые треки,
     порог 0,5 — так человек, частично закрытый другим, не теряет номер;
  4. оставшиеся уверенные детекции ↔ треки-кандидаты прошлого кадра (порог 0,7), кандидаты без
     пары удаляются;
  5. новые треки — из оставшихся детекций с уверенностью ≥ new_track_thresh; номер становится
     видимым со второго подряд кадра (кроме самого первого кадра видео);
  6. потерянный трек хранится track_buffer обработанных кадров, затем удаляется.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from src.tracking.base_tracker import BaseTracker
from src.tracking.kalman import KalmanBoxFilter

logger = logging.getLogger(__name__)

TRACKED, LOST, REMOVED = 1, 2, 3
SECOND_MATCH_THRESH = 0.5  # проход 2: слабые детекции
UNCONFIRMED_MATCH_THRESH = 0.7  # проход 3: кандидаты прошлого кадра
DUPLICATE_IOU_DIST = 0.15  # сопровождаемый и потерянный трек почти совпали — дубль


@dataclass(eq=False)
class _Track:
    xyxy: np.ndarray
    score: float
    cls: int
    idx: int  # номер детекции на текущем кадре
    track_id: int = 0
    state: int = 0
    activated: bool = False
    start_frame: int = 0
    end_frame: int = 0
    mean: np.ndarray | None = field(default=None, repr=False)
    cov: np.ndarray | None = field(default=None, repr=False)

    def box(self, kf: KalmanBoxFilter) -> np.ndarray:
        return self.xyxy if self.mean is None else kf.to_xyxy(self.mean)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU всех пар рамок x1, y1, x2, y2: a (n, 4) × b (m, 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def linear_assignment(cost: np.ndarray, thresh: float):
    """Оптимальные пары со стоимостью не выше thresh (венгерский алгоритм, вариант Йонкера —
    Волгенанта из пакета lap, BSD). Каждой строке и столбцу разрешено остаться без пары
    со стоимостью thresh/2 — как в авторской реализации ByteTrack."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    try:
        import lap

        _, x, _ = lap.lapjv(cost, extend_cost=True, cost_limit=thresh)
        pairs = [(i, int(j)) for i, j in enumerate(x) if j >= 0]
    except ImportError:  # pragma: no cover - lap входит в зависимости
        from scipy.optimize import linear_sum_assignment

        big = np.full((n + m, n + m), 1e6)
        big[:n, :m] = np.where(cost <= thresh, cost, 1e6)
        big[:n, m:][np.eye(n, dtype=bool)] = thresh / 2
        big[n:, :m][np.eye(m, dtype=bool)] = thresh / 2
        big[n:, m:] = 0
        rows, cols = linear_sum_assignment(big)
        pairs = [(int(i), int(j)) for i, j in zip(rows, cols, strict=True) if i < n and j < m]
    used_r = {i for i, _ in pairs}
    used_c = {j for _, j in pairs}
    return (
        pairs,
        [i for i in range(n) if i not in used_r],
        [j for j in range(m) if j not in used_c],
    )


class ByteTrack:
    """Ядро трекера: на вход рамки кадра, на выход — подтверждённые треки этого кадра."""

    layout = "xyah"

    def __init__(self, args: SimpleNamespace):
        self.high = float(args.track_high_thresh)
        self.low = float(args.track_low_thresh)
        self.new = float(args.new_track_thresh)
        self.match = float(args.match_thresh)
        self.fuse_score = bool(getattr(args, "fuse_score", True))
        self.buffer = int(args.track_buffer)
        self.kf = KalmanBoxFilter(self.layout)
        self.tracked: list[_Track] = []
        self.lost: list[_Track] = []
        self.frame = 0
        self._next_id = 0

    # ------------------------------------------------------------------ шаги трека
    def _activate(self, t: _Track) -> None:
        self._next_id += 1
        t.track_id = self._next_id
        t.mean, t.cov = self.kf.initiate(self.kf.to_measurement(t.xyxy))
        t.state = TRACKED
        t.activated = self.frame == 1
        t.start_frame = t.end_frame = self.frame

    def _update(self, t: _Track, det: _Track) -> None:
        t.mean, t.cov = self.kf.update(t.mean, t.cov, self.kf.to_measurement(det.xyxy))
        t.state = TRACKED
        t.activated = True
        t.score, t.cls, t.idx = det.score, det.cls, det.idx
        t.end_frame = self.frame

    def _predict(self, tracks: list[_Track]) -> None:
        for t in tracks:
            mean = t.mean.copy()
            if t.state != TRACKED:  # у потерянного трека размер рамки не продолжает меняться
                mean[7] = 0
                if self.layout == "xywh":
                    mean[6] = 0
            t.mean, t.cov = self.kf.predict(mean, t.cov)

    def _camera_motion(self, image: np.ndarray | None, tracks: list[_Track]) -> None:
        """ByteTrack движение камеры не учитывает; BoT-SORT переопределяет."""

    def _distance(self, tracks: list[_Track], dets: list[_Track], fuse: bool) -> np.ndarray:
        a = np.array([t.box(self.kf) for t in tracks]).reshape(-1, 4)
        b = np.array([d.xyxy for d in dets]).reshape(-1, 4)
        iou = iou_matrix(a, b)
        if fuse and self.fuse_score and len(dets):
            iou = iou * np.array([d.score for d in dets])[None, :]
        return 1 - iou

    # ------------------------------------------------------------------ кадр
    def update(
        self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, image: np.ndarray | None
    ) -> list[_Track]:
        self.frame += 1
        dets = [
            _Track(xyxy[i].astype(np.float64), float(conf[i]), int(cls[i]), i)
            for i in range(len(conf))
        ]
        strong = [d for d in dets if d.score >= self.high]
        weak = [d for d in dets if self.low < d.score < self.high]

        unconfirmed = [t for t in self.tracked if not t.activated]
        confirmed = [t for t in self.tracked if t.activated]
        pool = confirmed + [t for t in self.lost if t not in confirmed]
        self._predict(pool + unconfirmed)
        self._camera_motion(image, pool + unconfirmed)

        activated: list[_Track] = []
        refound: list[_Track] = []
        lost_now: list[_Track] = []

        def apply(pairs, tracks, found):
            for i, j in pairs:
                t = tracks[i]
                (activated if t.state == TRACKED else refound).append(t)
                self._update(t, found[j])

        # проход 1: уверенные детекции
        pairs, u_track, u_strong = linear_assignment(
            self._distance(pool, strong, fuse=True), self.match
        )
        apply(pairs, pool, strong)
        # проход 2: слабые детекции и сопровождаемые треки, оставшиеся без пары
        remain = [pool[i] for i in u_track if pool[i].state == TRACKED]
        pairs, u_remain, _ = linear_assignment(
            self._distance(remain, weak, fuse=False), SECOND_MATCH_THRESH
        )
        apply(pairs, remain, weak)
        for i in u_remain:
            remain[i].state = LOST
            lost_now.append(remain[i])
        # проход 3: кандидаты прошлого кадра
        rest = [strong[j] for j in u_strong]
        pairs, u_unc, u_rest = linear_assignment(
            self._distance(unconfirmed, rest, fuse=True), UNCONFIRMED_MATCH_THRESH
        )
        for i, j in pairs:
            self._update(unconfirmed[i], rest[j])
            activated.append(unconfirmed[i])
        for i in u_unc:  # кандидат не подтвердился на втором кадре
            unconfirmed[i].state = REMOVED
        # новые треки
        for j in u_rest:
            if rest[j].score >= self.new:
                self._activate(rest[j])
                activated.append(rest[j])
        # потерянные слишком давно
        for t in self.lost:
            if t.state != TRACKED and self.frame - t.end_frame > self.buffer:
                t.state = REMOVED

        tracked = [t for t in self.tracked if t.state == TRACKED]
        for t in activated + refound:
            if t not in tracked:
                tracked.append(t)
        lost = [t for t in self.lost if t.state == LOST and t not in tracked]
        lost += [t for t in lost_now if t not in lost]
        self.tracked, self.lost = self._remove_duplicates(tracked, lost)
        return [t for t in self.tracked if t.activated]

    def _remove_duplicates(self, tracked: list[_Track], lost: list[_Track]):
        """Сопровождаемый и потерянный трек на одном месте — оставляем более долгий."""
        if not tracked or not lost:
            return tracked, lost
        dist = self._distance(tracked, lost, fuse=False)
        drop_t, drop_l = set(), set()
        for i, j in zip(*np.where(dist < DUPLICATE_IOU_DIST), strict=True):
            age_t = tracked[i].end_frame - tracked[i].start_frame
            age_l = lost[j].end_frame - lost[j].start_frame
            (drop_l if age_t > age_l else drop_t).add(int(j if age_t > age_l else i))
        return (
            [t for k, t in enumerate(tracked) if k not in drop_t],
            [t for k, t in enumerate(lost) if k not in drop_l],
        )


class ByteTrackTracker(BaseTracker):
    name = "bytetrack"

    def _create(self, args: SimpleNamespace) -> ByteTrack:
        return ByteTrack(args)
