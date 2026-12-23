"""Базовый интерфейс трекера и реестр состояний треков.

Трекеры ByteTrack и BoT-SORT реализованы в проекте (src/tracking/bytetrack_tracker.py,
botsort_tracker.py) — без пакета ultralytics (AGPL-3.0).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from types import SimpleNamespace

import numpy as np

from src.core.settings import TrackingSettings
from src.core.types import Detection, Track


class TrackRegistry:
    """Хранит долгоживущее состояние треков (история, время, распознавание)."""

    def __init__(self, history_length: int = 50, retention_seconds: float = 30.0):
        self.history_length = history_length
        self.retention_seconds = retention_seconds
        self.tracks: dict[int, Track] = {}

    def observe(self, track_id: int, det: Detection, t: float) -> Track:
        tr = self.tracks.get(track_id)
        if tr is None:
            tr = Track(
                track_id=track_id,
                bbox=det.bbox,
                confidence=det.confidence,
                first_seen=t,
                history=deque(maxlen=self.history_length),
            )
            self.tracks[track_id] = tr
        tr.bbox = det.bbox
        tr.confidence = det.confidence
        tr.keypoints = det.keypoints
        tr.last_seen = t
        x1, _, x2, y2 = det.bbox
        tr.history.append((t, (x1 + x2) / 2, y2))
        return tr

    def prune(self, now: float) -> set[int]:
        """Удаляет давно не наблюдавшиеся треки; возвращает их ID."""
        stale = {
            tid for tid, tr in self.tracks.items() if now - tr.last_seen > self.retention_seconds
        }
        for tid in stale:
            del self.tracks[tid]
        return stale


class BaseTracker(ABC):
    name: str = ""

    def __init__(self, settings: TrackingSettings, frame_rate: float):
        self.settings = settings
        self.frame_rate = max(1.0, float(frame_rate))
        self.registry = TrackRegistry(settings.history_length)
        self._impl = self._create(self._args())

    def _args(self) -> SimpleNamespace:
        s = self.settings
        # Буфер потерянного трека задаётся в секундах и переводится в число ОБРАБОТАННЫХ кадров.
        return SimpleNamespace(
            tracker_type=self.name,
            track_high_thresh=s.track_high_thresh,
            track_low_thresh=s.track_low_thresh,
            new_track_thresh=s.new_track_thresh,
            track_buffer=max(1, int(round(self.frame_rate * s.track_buffer_seconds))),
            match_thresh=s.match_thresh,
            fuse_score=True,
            gmc_method=s.botsort.gmc_method,
            proximity_thresh=s.botsort.proximity_thresh,
            appearance_thresh=s.botsort.appearance_thresh,
            with_reid=s.botsort.with_reid,
        )

    @abstractmethod
    def _create(self, args: SimpleNamespace): ...

    def reset(self) -> None:
        self._impl = self._create(self._args())
        self.registry = TrackRegistry(self.settings.history_length)

    def update(
        self, detections: list[Detection], image: np.ndarray | None, t: float
    ) -> list[Track]:
        """Сопоставляет детекции с треками. Возвращает треки, подтверждённые на этом кадре."""
        if detections:
            xyxy = np.array([d.bbox for d in detections], dtype=np.float64)
            conf = np.array([d.confidence for d in detections], dtype=np.float64)
            cls = np.array([d.class_id for d in detections], dtype=np.int64)
        else:
            xyxy = np.zeros((0, 4))
            conf = np.zeros((0,))
            cls = np.zeros((0,), dtype=np.int64)
        active: list[Track] = []
        for tr in self._impl.update(xyxy, conf, cls, image):
            src = detections[tr.idx] if 0 <= tr.idx < len(detections) else None
            det = Detection(
                bbox=tuple(float(v) for v in tr.box(self._impl.kf)),  # type: ignore[arg-type]
                confidence=tr.score,
                class_id=tr.cls,
                keypoints=src.keypoints if src is not None else None,
            )
            active.append(self.registry.observe(tr.track_id, det, t))
        return active
