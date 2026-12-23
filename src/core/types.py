"""Общие структуры данных — контракты между модулями пайплайна."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 в пикселях


class AccessStatus(str, Enum):
    ALLOWED = "allowed"
    DENIED = "denied"
    UNKNOWN = "unknown"
    UNCERTAIN = "uncertain"

    @property
    def label_ru(self) -> str:
        return ACCESS_LABELS_RU[self]


ACCESS_LABELS_RU = {
    AccessStatus.ALLOWED: "Допущен",
    AccessStatus.DENIED: "Нет допуска",
    AccessStatus.UNKNOWN: "Неизвестный",
    AccessStatus.UNCERTAIN: "Неопределённо",
}


class RecognitionStatus(str, Enum):
    RECOGNIZED = "recognized"
    UNKNOWN = "unknown"  # лицо качественное, но в базе такого человека нет
    UNCERTAIN = "uncertain"  # лица нет / плохое качество / недостаточная уверенность
    PENDING = "pending"  # распознавание ещё не выполнялось


class EventType(str, Enum):
    ZONE_INTRUSION = "zone_intrusion"  # ноги впервые в зоне — сигнал сразу, без порога
    ZONE_ENTER = "zone_enter"
    ZONE_EXIT = "zone_exit"
    ZONE_DWELL_CONFIRMED = "zone_dwell_confirmed"
    ACCESS_REVIEW_REQUIRED = "access_review_required"
    ACCESS_STATUS_CHANGED = "access_status_changed"


@dataclass
class FrameData:
    image: np.ndarray
    frame_index: int
    timestamp_s: float  # позиция в видео (файл) или монотонное время от старта (поток)
    camera_id: int
    wall_time: datetime | None = None
    time_type: str = "video_position"  # video_position | video_derived | wall_clock
    gap_before_s: float = 0.0  # длительность разрыва сигнала перед этим кадром

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass
class Detection:
    bbox: BBox
    confidence: float
    class_id: int = 0
    keypoints: np.ndarray | None = None  # (17, 3): x, y, conf — формат COCO


@dataclass
class Track:
    track_id: int
    bbox: BBox
    confidence: float
    keypoints: np.ndarray | None = None
    first_seen: float = 0.0
    last_seen: float = 0.0
    history: deque = field(default_factory=lambda: deque(maxlen=50))
    zones_inside: set[int] = field(default_factory=set)
    zone_states: dict[int, str] = field(default_factory=dict)
    recognition: RecognitionResult | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2, y2


@dataclass
class FaceDetection:
    bbox: BBox  # в координатах полного кадра
    score: float
    landmarks: np.ndarray  # (5, 2): правый глаз, левый глаз, нос, правый/левый угол рта
    raw: np.ndarray | None = None  # исходная строка YuNet (нужна SFace.alignCrop)


@dataclass
class FaceQuality:
    size_px: float
    sharpness: float
    yaw_ratio: float
    detector_score: float
    score: float  # итоговая оценка 0..1
    acceptable: bool
    reason: str = ""


@dataclass
class RecognitionResult:
    track_id: int
    status: RecognitionStatus
    employee_id: int | None = None
    employee_name: str | None = None
    confidence: float | None = None
    model: str = ""
    reason: str = ""
    quality: float | None = None
    timestamp_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "employee_id": self.employee_id,
            "employee_name": self.employee_name,
            "confidence": None if self.confidence is None else round(float(self.confidence), 4),
            "status": self.status.value,
            "model": self.model,
            "reason": self.reason,
        }


@dataclass
class ZoneEvent:
    event_type: EventType
    camera_id: int
    zone_id: int
    track_id: int
    timestamp_s: float  # момент события по временной шкале видео
    detected_at_s: float  # момент, когда система зафиксировала событие
    zone_name: str = ""
    dwell_seconds: float = 0.0
    reason: str = ""
    access_status: AccessStatus | None = None
    recognition: RecognitionResult | None = None
    extra: dict[str, Any] = field(default_factory=dict)
