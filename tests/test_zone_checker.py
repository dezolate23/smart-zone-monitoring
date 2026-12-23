from __future__ import annotations

import numpy as np
import pytest

from src.core.settings import ZoneSettings
from src.zones.zone_checker import (
    AnklesMethod,
    AreaOverlapMethod,
    BottomCenterMethod,
    CenterMethod,
    create_zone_checker,
)
from src.zones.zone_manager import Zone, ZoneManager, ZoneValidationError

W = H = 1000


@pytest.fixture
def poly(square_zone):
    return square_zone.pixel_polygon(W, H)


def kps_with_ankles(left, right, conf=0.9):
    k = np.zeros((17, 3), dtype=np.float32)
    k[15] = [*left, conf]
    k[16] = [*right, conf]
    return k


class TestPointMethods:
    def test_outside(self, poly):
        bbox = (10, 10, 100, 200)
        for m in (CenterMethod(), BottomCenterMethod()):
            assert not m.check(bbox, poly).inside

    def test_inside(self, poly):
        bbox = (400, 300, 500, 600)
        for m in (CenterMethod(), BottomCenterMethod()):
            assert m.check(bbox, poly).inside

    def test_on_boundary_counts_inside(self, poly):
        # нижняя середина ровно на нижней границе зоны (y=750)
        bbox = (450, 500, 550, 750)
        assert BottomCenterMethod().check(bbox, poly).inside

    def test_boundary_tolerance(self, poly):
        bbox = (450, 500, 550, 753)  # 3 px ниже границы
        assert BottomCenterMethod(tolerance_px=5).check(bbox, poly).inside
        assert not BottomCenterMethod(tolerance_px=0).check(bbox, poly).inside

    def test_center_vs_bottom_center_differ(self, poly):
        # человек стоит перед зоной: ноги ниже зоны, центр рамки — внутри
        bbox = (450, 500, 550, 900)
        assert CenterMethod().check(bbox, poly).inside
        assert not BottomCenterMethod().check(bbox, poly).inside


class TestAreaOverlap:
    def test_ratio(self, poly):
        bbox = (650, 300, 850, 500)  # половина рамки внутри
        res = AreaOverlapMethod(threshold=0.3).check(bbox, poly)
        assert res.score == pytest.approx(0.5, abs=1e-6)
        assert res.inside
        assert not AreaOverlapMethod(threshold=0.6).check(bbox, poly).inside

    def test_degenerate_bbox(self, poly):
        assert not AreaOverlapMethod().check((500, 500, 500, 500), poly).inside

    def test_invalid_threshold(self):
        with pytest.raises(ValueError):
            AreaOverlapMethod(threshold=0)


class TestAnkles:
    def test_uses_keypoints(self, poly):
        bbox = (450, 100, 550, 900)  # нижняя середина вне зоны
        kps = kps_with_ankles((480, 700), (520, 700))
        res = AnklesMethod().check(bbox, poly, kps)
        assert res.inside and not res.fallback

    def test_fallback_when_low_confidence(self, poly):
        bbox = (450, 300, 550, 600)
        kps = kps_with_ankles((480, 900), (520, 900), conf=0.1)
        res = AnklesMethod(min_confidence=0.5).check(bbox, poly, kps)
        assert res.fallback and res.inside

    def test_fallback_without_keypoints(self, poly):
        res = AnklesMethod().check((10, 10, 50, 50), poly, None)
        assert res.fallback and not res.inside

    def test_mode_any_vs_all(self, poly):
        bbox = (700, 300, 800, 700)
        kps = kps_with_ankles((740, 700), (780, 700))  # одна нога внутри, другая снаружи
        assert AnklesMethod(mode="any").check(bbox, poly, kps).inside
        assert not AnklesMethod(mode="all").check(bbox, poly, kps).inside


def test_same_interface_for_all_methods(poly):
    s = ZoneSettings()
    for name in ("center", "bottom_center", "area_overlap", "ankles"):
        res = create_zone_checker(name, s).check((400, 300, 500, 600), poly, None)
        assert res.method == name
        assert isinstance(res.inside, bool)
    with pytest.raises(ValueError):
        create_zone_checker("magic", s)


@pytest.mark.parametrize("w,h", [(640, 480), (1280, 720), (1920, 1080), (3840, 2160)])
def test_different_resolutions(square_zone, w, h):
    poly = square_zone.pixel_polygon(w, h)
    bbox = (0.45 * w, 0.3 * h, 0.55 * w, 0.6 * h)  # одинаковое относительное положение
    assert BottomCenterMethod().check(bbox, poly).inside
    outside = (0.05 * w, 0.05 * h, 0.15 * w, 0.2 * h)
    assert not BottomCenterMethod().check(outside, poly).inside


class TestZoneValidation:
    def test_too_few_points(self):
        with pytest.raises(ValueError):
            Zone(zone_id=1, name="x", camera_id=1, polygon=[(0, 0), (1, 1)])

    def test_out_of_range(self):
        with pytest.raises(ValueError):
            Zone(zone_id=1, name="x", camera_id=1, polygon=[(0, 0), (1.5, 0), (1, 1)])

    def test_self_intersection(self):
        bowtie = [(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)]
        with pytest.raises(ValueError):
            Zone(zone_id=1, name="x", camera_id=1, polygon=bowtie)

    def test_degenerate_area(self):
        with pytest.raises(ValueError):
            Zone(zone_id=1, name="x", camera_id=1, polygon=[(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)])


class TestZoneManager:
    def test_crud_and_persistence(self, tmp_path, square_zone):
        path = tmp_path / "zones.yaml"
        zm = ZoneManager(path, max_zones_per_camera=3)
        zm.upsert(square_zone)
        zm2 = ZoneManager(path)
        assert zm2.get(1).name == "Тестовая"
        zm.set_allowed(1, [5, 5, 2])
        assert zm.get(1).allowed_employee_ids == [2, 5]
        zm.remove_employee(5)
        assert zm.get(1).allowed_employee_ids == [2]
        assert zm.delete(1)
        assert zm.list_zones() == []

    def test_max_zones_per_camera(self, tmp_path, square_zone):
        zm = ZoneManager(tmp_path / "z.yaml", max_zones_per_camera=2)
        for i in (1, 2):
            zm.upsert(square_zone.model_copy(update={"zone_id": i}))
        with pytest.raises(ZoneValidationError):
            zm.upsert(square_zone.model_copy(update={"zone_id": 3}))
        zm.upsert(
            square_zone.model_copy(update={"zone_id": 3, "camera_id": 2})
        )  # другая камера — можно

    def test_hot_reload(self, tmp_path, square_zone):
        path = tmp_path / "z.yaml"
        zm = ZoneManager(path)
        zm.upsert(square_zone)
        other = ZoneManager(path)
        zm.upsert(square_zone.model_copy(update={"name": "Изменённая"}))
        import os
        import time

        os.utime(path, (time.time() + 5, time.time() + 5))
        assert other.reload_if_changed()
        assert other.get(1).name == "Изменённая"


def test_bottom_occlusion_detection():
    from src.zones.zone_checker import is_bottom_occluded

    behind = (450, 250, 550, 540)
    front = (380, 320, 640, 690)  # ближе к камере, закрывает ноги
    side = (700, 320, 800, 690)  # рядом, не перекрывает
    assert is_bottom_occluded(behind, [behind, front], 720)
    assert not is_bottom_occluded(front, [behind, front], 720)
    assert not is_bottom_occluded(behind, [behind, side], 720)
