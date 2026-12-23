"""BoT-SORT: ByteTrack + компенсация движения камеры (GMC) + фильтр Калмана по ширине и высоте.

Алгоритм — Aharon и др., «BoT-SORT: Robust Associations Multi-Pedestrian Tracking» (2022;
авторский код опубликован под MIT). Реализация собственная, без пакета ultralytics.
Перед сопоставлением прогнозы треков переносятся преобразованием фона между кадрами
(src/tracking/gmc.py) — номера людей держатся, когда камера поворачивается или дрожит.
Сопоставление по внешнему виду (ReID) не используется: параметр ``with_reid`` игнорируется.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from src.core.settings import TrackingSettings
from src.tracking.base_tracker import BaseTracker
from src.tracking.bytetrack_tracker import ByteTrack, ByteTrackTracker, _Track
from src.tracking.gmc import CameraMotion

logger = logging.getLogger(__name__)


class BotSort(ByteTrack):
    layout = "xywh"

    def __init__(self, args: SimpleNamespace):
        super().__init__(args)
        self.gmc = CameraMotion(getattr(args, "gmc_method", "sparseOptFlow"))
        if getattr(args, "with_reid", False):
            logger.warning("Сопоставление по внешнему виду (ReID) не поддерживается и отключено")

    def _camera_motion(self, image: np.ndarray | None, tracks: list[_Track]) -> None:
        m = self.gmc.estimate(image)
        if not tracks or np.allclose(m, np.eye(2, 3)):
            return
        r8 = np.kron(np.eye(4), m[:, :2])  # поворот и масштаб — для каждой пары координат
        for t in tracks:
            t.mean = r8 @ t.mean
            t.mean[:2] += m[:, 2]
            t.cov = r8 @ t.cov @ r8.T


class BotSortTracker(BaseTracker):
    name = "botsort"

    def _create(self, args: SimpleNamespace) -> BotSort:
        return BotSort(args)


TRACKERS = ("bytetrack", "botsort")


def create_tracker(name: str, settings: TrackingSettings, frame_rate: float) -> BaseTracker:
    if name == "bytetrack":
        return ByteTrackTracker(settings, frame_rate)
    if name == "botsort":
        return BotSortTracker(settings, frame_rate)
    raise ValueError(f"Неизвестный трекер: {name}")
