"""Положение зон на текущем кадре: ручные поправки контура и компенсация движения камеры.

Зона хранится как контур на опорном кадре (``Zone.polygon`` на секунде ``reference_time_s``)
плюс необязательные ручные поправки на других секундах (``Zone.keyframes``, как ключевые кадры
CVAT). Если камера неподвижна, контур между поправками переносится линейно по времени.

Если камера движется (поворотная, переносная, на технике — признак «Камера движется» в
справочнике или параметр обработки), движение оценивается по изображению:
особые точки ORB на опорном и текущем кадрах → сопоставление (тест Лоу) → модель движения
методом RANSAC (подобие: сдвиг, поворот, масштаб; либо гомография). Контур опорного кадра
переносится этой моделью на текущий кадр. Люди в кадре исключаются из поиска точек — они
движутся сами по себе. Если оценка ненадёжна (мало совпадений, неправдоподобный масштаб),
зона переносится по движению относительно предыдущего кадра, а если и это не удалось —
остаётся на прежнем месте.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.core.settings import MotionSettings
from src.core.types import BBox
from src.zones.zone_manager import Zone

logger = logging.getLogger(__name__)

Points = list[tuple[float, float]]


@dataclass
class Features:
    points: np.ndarray  # (N, 2) в координатах полного кадра
    descriptors: np.ndarray | None


@dataclass
class MotionEstimate:
    matrix: np.ndarray  # 3×3: точки опорного кадра → точки текущего
    inliers: int
    matches: int


class MotionEstimator:
    def __init__(self, settings: MotionSettings | None = None):
        self.s = settings or MotionSettings()
        self._orb = cv2.ORB_create(nfeatures=self.s.max_features, fastThreshold=10)
        # FLANN-LSH: в 2–4 раза быстрее полного перебора при той же точности (замер на
        # ролике с движущейся камерой: 14 мс против 64 мс на кадр рядом с YOLO на CPU)
        self._matcher = (
            cv2.FlannBasedMatcher(
                {"algorithm": 6, "table_number": 6, "key_size": 12, "multi_probe_level": 1},
                {"checks": 32},
            )
            if self.s.matcher == "flann"
            else cv2.BFMatcher(cv2.NORM_HAMMING)
        )

    def features(self, image: np.ndarray, exclude: Sequence[BBox] = ()) -> Features:
        h, w = image.shape[:2]
        scale = min(1.0, self.s.work_width / w)
        small = (
            cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else image
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in exclude:  # люди движутся сами по себе — их точки не учитываются
            cv2.rectangle(
                mask,
                (int(x1 * scale), int(y1 * scale)),
                (int(x2 * scale), int(y2 * scale)),
                0,
                -1,
            )
        kps, des = self._orb.detectAndCompute(gray, mask)
        pts = np.float32([k.pt for k in kps]).reshape(-1, 2) / scale
        return Features(pts, des)

    def estimate(self, src: Features, dst: Features) -> MotionEstimate | None:
        """Модель движения «опорный кадр → текущий» или None, если оценка ненадёжна."""
        if (
            src.descriptors is None
            or dst.descriptors is None
            or len(src.descriptors) < self.s.min_inliers
            or len(dst.descriptors) < self.s.min_inliers
        ):
            return None
        try:
            pairs = self._matcher.knnMatch(src.descriptors, dst.descriptors, k=2)
        except cv2.error as exc:  # вырожденный набор точек (почти однотонный кадр)
            logger.debug("Сопоставление точек не удалось", extra={"error": str(exc)})
            return None
        good = [
            p[0] for p in pairs if len(p) == 2 and p[0].distance < self.s.ratio_test * p[1].distance
        ]
        if len(good) < self.s.min_inliers:
            return None
        a = src.points[[m.queryIdx for m in good]]
        b = dst.points[[m.trainIdx for m in good]]
        if self.s.model == "homography":
            m, inl = cv2.findHomography(a, b, cv2.RANSAC, self.s.ransac_threshold_px)
        else:
            m2, inl = cv2.estimateAffinePartial2D(
                a, b, method=cv2.RANSAC, ransacReprojThreshold=self.s.ransac_threshold_px
            )
            m = None if m2 is None else np.vstack([m2, [0.0, 0.0, 1.0]])
        n = int(inl.sum()) if inl is not None else 0
        if m is None or n < self.s.min_inliers or not self._plausible(m):
            return None
        return MotionEstimate(m.astype(np.float64), n, len(good))

    def _plausible(self, m: np.ndarray) -> bool:
        if not np.all(np.isfinite(m)) or abs(m[2, 2]) < 1e-9:
            return False
        lin = m[:2, :2] / m[2, 2]
        det = float(np.linalg.det(lin))
        if det <= 0:  # зеркальное отражение — заведомо ошибка
            return False
        scale = det**0.5
        lim = self.s.max_scale_change
        return (1 - lim) <= scale <= (1 + lim)


def transform_points(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(1, -1, 2).astype(np.float64), m)[0]


@dataclass
class PositionerStats:
    frames: int = 0
    direct: int = 0  # зона перенесена по сопоставлению с опорным кадром
    reference: int = 0  # найдена по кадрам эталонного видео (зона размечена на другом видео)
    chained: int = 0  # по движению относительно предыдущего кадра (запасной путь)
    held: int = 0  # оценка не удалась — зона осталась на прежнем месте
    anchor_frames_missing: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "frames": self.frames,
            "direct": self.direct,
            "reference": self.reference,
            "chained": self.chained,
            "held": self.held,
            "anchor_frames_missing": self.anchor_frames_missing,
        }


def _resolved(p: str | Path | None) -> Path | None:
    if p is None:
        return None
    try:
        return Path(p).resolve()
    except (OSError, ValueError):  # адрес потока, а не файл
        return None


def read_video_frame(path: Path, seconds: float) -> np.ndarray | None:
    """Кадр видеофайла на заданной секунде (для кадров эталонного видео)."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seconds) * 1000.0)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


class ZonePositioner:
    """Контуры зон (доли кадра) на каждом кадре одной обработки.

    ``read_frame_at(seconds)`` — чтение кадра того же видео на заданной секунде (для файлов);
    по нему берутся опорные кадры основного контура и ручных поправок. Для потока с камеры
    его нет: опорным считается первый обработанный кадр.

    Эталон. Если зона размечена на другом видео (``Zone.reference_video``, путь относительно
    ``reference_root``), секунды её поправок к обрабатываемому видео не относятся. Тогда
    кадр сопоставляется со всеми кадрами разметки эталона (основной контур и поправки),
    берётся самый похожий, и его контур переносится на кадр. Для неподвижной камеры без
    поправок — просто основной контур эталона.
    """

    def __init__(
        self,
        settings: MotionSettings | None,
        follow_motion: bool,
        read_frame_at: Callable[[float], np.ndarray | None] | None = None,
        source: str | Path | None = None,
        reference_root: Path | None = None,
        read_reference: Callable[[Path, float], np.ndarray | None] = read_video_frame,
    ):
        self.follow_motion = follow_motion
        self.estimator = MotionEstimator(settings)
        self.read_frame_at = read_frame_at
        self.source = _resolved(source)
        self.reference_root = reference_root
        self.read_reference = read_reference
        self.stats = PositionerStats()
        self._anchor_feats: dict[float, Features | None] = {}
        self._ref_feats: dict[tuple[str, float], Features | None] = {}
        self._first: Features | None = None
        self._prev: Features | None = None
        self._last: dict[int, np.ndarray] = {}  # последний контур зоны, пиксели

    def reference_path(self, z: Zone) -> Path | None:
        """Эталонное видео зоны, если оно есть и это НЕ обрабатываемое видео."""
        if not z.reference_video or self.reference_root is None:
            return None
        p = self.reference_root / z.reference_video
        if not p.exists() or _resolved(p) == self.source:
            return None
        return p

    def _matches(self, z: Zone, ref: Path | None) -> bool:
        """Нужно ли искать зону по изображению на этом кадре."""
        return self.follow_motion or (ref is not None and z.has_keyframes)

    def is_dynamic(self, zones: Sequence[Zone]) -> bool:
        return self.follow_motion or any(z.has_keyframes for z in zones)

    def update(
        self, image: np.ndarray, t: float, zones: Sequence[Zone], exclude: Sequence[BBox] = ()
    ) -> dict[int, Points]:
        refs = {z.zone_id: self.reference_path(z) for z in zones}

        def static(z: Zone) -> Points:
            # на чужом видео секунды поправок не имеют смысла — основной контур эталона
            return z.polygon if refs[z.zone_id] is not None else z.polygon_at(t)

        if not any(self._matches(z, refs[z.zone_id]) for z in zones):
            return {z.zone_id: static(z) for z in zones}
        h, w = image.shape[:2]
        size = np.array([w, h], np.float64)
        cur = self.estimator.features(image, exclude)
        if self._first is None:
            self._first = cur
        self.stats.frames += 1
        direct: dict[float, MotionEstimate | None] = {}
        chain: list[MotionEstimate | None] = []  # вычисляется лениво, один раз на кадр

        def from_anchor(at: float, poly: Points) -> np.ndarray | None:
            key = round(at, 3)
            if key not in direct:
                ref = self._anchor_features(key)
                direct[key] = self.estimator.estimate(ref, cur) if ref is not None else None
            est = direct[key]
            return None if est is None else transform_points(est.matrix, np.array(poly) * size)

        out: dict[int, Points] = {}
        for z in zones:
            ref = refs[z.zone_id]
            if not self._matches(z, ref):
                out[z.zone_id] = static(z)
                continue
            if ref is not None:
                pix = self._from_reference(z, ref, cur, size)
                if pix is not None:
                    self.stats.reference += 1
            else:
                pix = self._blend(z, t, from_anchor)
                if pix is not None:
                    self.stats.direct += 1
            if pix is None and z.zone_id in self._last and self._prev is not None:
                if not chain:
                    chain.append(self.estimator.estimate(self._prev, cur))
                if chain[0] is not None:
                    pix = transform_points(chain[0].matrix, self._last[z.zone_id])
                    self.stats.chained += 1
                else:
                    pix = self._last[z.zone_id]
                    self.stats.held += 1
            elif pix is None:
                pix = np.array(static(z)) * size
                self.stats.held += 1
            self._last[z.zone_id] = pix
            out[z.zone_id] = [(float(x) / w, float(y) / h) for x, y in pix]
        self._prev = cur
        return out

    @staticmethod
    def _blend(
        z: Zone, t: float, from_anchor: Callable[[float, Points], np.ndarray | None]
    ) -> np.ndarray | None:
        """Между двумя соседними контурами (основной и поправки) — взвешенное по времени
        среднее перенесённых контуров; иначе — ближайший контур."""
        anchors = z.anchors()
        before = [a for a in anchors if a[0] <= t]
        after = [a for a in anchors if a[0] > t]
        if before and after and len(before[-1][1]) == len(after[0][1]):
            (t0, p0), (t1, p1) = before[-1], after[0]
            q0, q1 = from_anchor(t0, p0), from_anchor(t1, p1)
            if q0 is not None and q1 is not None:
                a = (t - t0) / (t1 - t0)
                return (1 - a) * q0 + a * q1
            if q0 is not None or q1 is not None:
                return q0 if q0 is not None else q1
            return None
        at, poly = z.nearest_anchor(t)
        return from_anchor(at, poly)

    def _from_reference(
        self, z: Zone, ref: Path, cur: Features, size: np.ndarray
    ) -> np.ndarray | None:
        """Самый похожий кадр разметки эталона (по числу совпавших точек) → его контур на кадре."""
        best: tuple[int, np.ndarray] | None = None
        for at, poly in z.anchors():
            feats = self._reference_features(ref, at)
            est = self.estimator.estimate(feats, cur) if feats is not None else None
            if est is not None and (best is None or est.inliers > best[0]):
                best = (est.inliers, transform_points(est.matrix, np.array(poly) * size))
        return None if best is None else best[1]

    def _reference_features(self, ref: Path, at: float) -> Features | None:
        key = (str(ref), round(at, 3))
        if key not in self._ref_feats:
            img = None
            try:
                img = self.read_reference(ref, at)
            except Exception as exc:  # noqa: BLE001 — кадр эталона недоступен
                logger.warning(
                    "Кадр эталона не прочитан", extra={"video": str(ref), "error": str(exc)}
                )
            if img is None:
                self.stats.anchor_frames_missing.append(at)
            self._ref_feats[key] = None if img is None else self.estimator.features(img)
        return self._ref_feats[key]

    def _anchor_features(self, at: float) -> Features | None:
        if at not in self._anchor_feats:
            img = None
            if self.read_frame_at is not None:
                try:
                    img = self.read_frame_at(at)
                except Exception as exc:  # noqa: BLE001 — опорный кадр недоступен: берём первый
                    logger.warning("Опорный кадр не прочитан", extra={"t": at, "error": str(exc)})
            if img is None:
                self.stats.anchor_frames_missing.append(at)
                self._anchor_feats[at] = self._first
            else:
                assert self.estimator is not None
                self._anchor_feats[at] = self.estimator.features(img)
        return self._anchor_feats[at]
