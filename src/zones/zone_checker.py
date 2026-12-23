"""Четыре метода определения нахождения человека в зоне с единым интерфейсом.

Все методы работают в пиксельных координатах кадра; полигон зоны переводится из
относительных координат под фактическое разрешение видео.
Точка, лежащая на границе или ближе ``boundary_tolerance_px`` к ней, считается внутри.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Point, Polygon, box

from src.core.settings import ZoneSettings
from src.core.types import BBox

LEFT_ANKLE, RIGHT_ANKLE = 15, 16


@dataclass
class ZoneCheckResult:
    inside: bool
    score: float  # для точечных методов 1/0, для area_overlap — доля пересечения
    method: str
    points: list[tuple[float, float]] = field(default_factory=list)
    fallback: bool = False


def _point_inside(polygon: Polygon, x: float, y: float, tolerance: float) -> bool:
    pt = Point(x, y)
    if polygon.covers(pt):
        return True
    return tolerance > 0 and polygon.exterior.distance(pt) <= tolerance


class ZoneCheckMethod(ABC):
    name: str = ""

    def __init__(self, tolerance_px: float = 0.0):
        self.tolerance_px = tolerance_px

    @abstractmethod
    def check(
        self, bbox: BBox, polygon: Polygon, keypoints: np.ndarray | None = None
    ) -> ZoneCheckResult:
        """Находится ли человек с рамкой ``bbox`` внутри ``polygon``."""


class CenterMethod(ZoneCheckMethod):
    name = "center"

    def check(self, bbox, polygon, keypoints=None):
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        inside = _point_inside(polygon, cx, cy, self.tolerance_px)
        return ZoneCheckResult(inside, float(inside), self.name, [(cx, cy)])


class BottomCenterMethod(ZoneCheckMethod):
    """Нижняя середина рамки ≈ точка контакта с полом (зона нанесена на пол)."""

    name = "bottom_center"

    def check(self, bbox, polygon, keypoints=None):
        x1, _, x2, y2 = bbox
        px, py = (x1 + x2) / 2, y2
        inside = _point_inside(polygon, px, py, self.tolerance_px)
        return ZoneCheckResult(inside, float(inside), self.name, [(px, py)])


class AreaOverlapMethod(ZoneCheckMethod):
    name = "area_overlap"

    def __init__(self, tolerance_px: float = 0.0, threshold: float = 0.3):
        super().__init__(tolerance_px)
        if not 0 < threshold <= 1:
            raise ValueError("Порог пересечения должен быть в (0, 1]")
        self.threshold = threshold

    def check(self, bbox, polygon, keypoints=None):
        x1, y1, x2, y2 = bbox
        rect = box(x1, y1, x2, y2)
        area = rect.area
        if area <= 0:
            return ZoneCheckResult(False, 0.0, self.name)
        ratio = rect.intersection(polygon).area / area
        return ZoneCheckResult(
            ratio >= self.threshold, float(ratio), self.name, [((x1 + x2) / 2, (y1 + y2) / 2)]
        )


class AnklesMethod(ZoneCheckMethod):
    """Щиколотки из pose estimation (COCO 15/16); fallback — нижняя середина рамки."""

    name = "ankles"

    def __init__(self, tolerance_px: float = 0.0, min_confidence: float = 0.5, mode: str = "any"):
        super().__init__(tolerance_px)
        self.min_confidence = min_confidence
        self.mode = mode
        self._fallback = BottomCenterMethod(tolerance_px)

    def check(self, bbox, polygon, keypoints=None):
        points: list[tuple[float, float]] = []
        if keypoints is not None and len(keypoints) > RIGHT_ANKLE:
            for idx in (LEFT_ANKLE, RIGHT_ANKLE):
                x, y, c = (float(v) for v in keypoints[idx][:3])
                if c >= self.min_confidence and x > 0 and y > 0:
                    points.append((x, y))
        if not points:
            res = self._fallback.check(bbox, polygon)
            return ZoneCheckResult(res.inside, res.score, self.name, res.points, fallback=True)
        flags = [_point_inside(polygon, x, y, self.tolerance_px) for x, y in points]
        inside = all(flags) if self.mode == "all" else any(flags)
        return ZoneCheckResult(inside, sum(flags) / len(flags), self.name, points)


def is_bottom_occluded(
    bbox: BBox, others: list[BBox], frame_height: float, tolerance_ratio: float = 0.02
) -> bool:
    """Нижняя кромка рамки закрыта человеком, стоящим ближе к камере.

    Признак: у другой рамки нижний край ниже (ближе к камере), её верх выше нашей нижней кромки
    (с допуском), и она перекрывает не менее половины ширины нашей рамки. Тогда видимая рамка
    обрезана, и ни нижняя середина, ни площадь не отражают положения ног.
    """
    x1, _, x2, y2 = bbox
    width = max(1e-6, x2 - x1)
    tol = tolerance_ratio * frame_height
    for o in others:
        if o == bbox:
            continue
        ox1, oy1, ox2, oy2 = o
        overlap = min(x2, ox2) - max(x1, ox1)
        if oy2 > y2 + tol and oy1 <= y2 + tol and overlap >= 0.5 * width:
            return True
    return False


ZONE_METHODS = ("center", "bottom_center", "area_overlap", "ankles")


def create_zone_checker(method: str, settings: ZoneSettings | None = None) -> ZoneCheckMethod:
    s = settings or ZoneSettings()
    tol = s.boundary_tolerance_px
    if method == "center":
        return CenterMethod(tol)
    if method == "bottom_center":
        return BottomCenterMethod(tol)
    if method == "area_overlap":
        return AreaOverlapMethod(tol, s.area_overlap_threshold)
    if method == "ankles":
        return AnklesMethod(tol, s.ankle_keypoint_confidence, s.ankle_mode)
    raise ValueError(f"Неизвестный метод проверки зоны: {method}")
