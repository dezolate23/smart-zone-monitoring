"""Разметка зоны по кадрам видео и эталон разметки для других видео той же камеры."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.settings import MotionSettings
from src.storage.database import Database
from src.ui.components.zone_canvas import image_data_url, parse_value
from src.ui.views.zones_editor import move_points, scale_points
from src.zones.zone_manager import Zone, ZoneKeyframe, ZoneManager
from src.zones.zone_motion import ZonePositioner
from tests.test_zone_motion import SQUARE, H, W, scene, view

REF = "camera_1/ref.mp4"
SHIFTED = [(x + 0.05, y) for x, y in SQUARE]


def zone(**kw) -> Zone:
    return Zone(zone_id=1, name="Z", camera_id=1, polygon=SQUARE, **kw)


# ---------------------------------------------------------------- правка контура зоны
def test_with_contour_adds_keyframe_and_sets_reference():
    z = zone(reference_time_s=0.0).with_contour(SHIFTED, 4.0, REF, as_keyframe=True)
    assert z.polygon == SQUARE and z.reference_video == REF
    assert [(kf.time_s, kf.polygon) for kf in z.keyframes] == [(4.0, SHIFTED)]
    assert z.keyframe_at(4.0) is not None and z.keyframe_at(5.0) is None
    # тот же кадр ещё раз — поправка заменяется, а не дублируется
    again = z.with_contour(SQUARE, 4.0, REF, as_keyframe=True)
    assert len(again.keyframes) == 1 and again.keyframes[0].polygon == SQUARE


def test_with_contour_on_reference_second_replaces_base():
    z = zone(reference_time_s=2.0, reference_video=REF)
    on_ref = z.with_contour(SHIFTED, 2.0, REF, as_keyframe=True)
    assert on_ref.polygon == SHIFTED and not on_ref.keyframes
    base = zone(keyframes=[ZoneKeyframe(time_s=6.0, polygon=SHIFTED)]).with_contour(
        SHIFTED, 6.0, REF, as_keyframe=False
    )
    assert base.polygon == SHIFTED and base.reference_time_s == 6.0 and not base.keyframes


def test_with_contour_on_other_video_makes_it_reference():
    z = zone(reference_video=REF, keyframes=[ZoneKeyframe(time_s=4.0, polygon=SHIFTED)])
    moved = z.with_contour(SHIFTED, 1.5, "camera_1/other.mp4", as_keyframe=True)
    assert moved.reference_video == "camera_1/other.mp4"
    assert moved.polygon == SHIFTED and moved.reference_time_s == 1.5 and not moved.keyframes
    # кадр не из видео (картинка, пустой фон) — меняется только контур
    plain = z.with_contour(SHIFTED, None, None, as_keyframe=True)
    assert plain.polygon == SHIFTED and plain.keyframes == z.keyframes


def test_without_keyframe():
    z = zone(keyframes=[ZoneKeyframe(time_s=4.0, polygon=SHIFTED)])
    assert not z.without_keyframe(4.0).keyframes
    assert len(z.without_keyframe(3.0).keyframes) == 1


def test_reference_video_persists(tmp_settings, tmp_path):
    db = Database.from_settings(tmp_settings)
    ZoneManager(tmp_path / "zones.yaml", db=db).upsert(zone(reference_video=REF))
    assert ZoneManager(None, db=db).get(1).reference_video == REF
    assert ZoneManager(tmp_path / "zones.yaml").get(1).reference_video == REF


def test_move_and_scale_contour_stay_in_frame():
    assert move_points(SQUARE, 0.1, -0.1)[0] == pytest.approx((0.3, 0.4))
    assert move_points([(0.98, 0.01)], 0.05, -0.05) == [(1.0, 0.0)]
    bigger = scale_points(SQUARE, 2.0)
    cx = sum(x for x, _ in SQUARE) / 4
    assert bigger[0][0] == pytest.approx(cx - (cx - SQUARE[0][0]) * 2, abs=1e-4)
    assert all(0 <= v <= 1 for p in scale_points(SQUARE, 10) for v in p)
    assert scale_points([], 2) == []


# ---------------------------------------------------------------- эталон при обработке
@pytest.fixture
def reference_root(tmp_path):
    (tmp_path / "camera_1").mkdir()
    (tmp_path / REF).write_bytes(b"")  # само видео читает подменённая функция
    return tmp_path


def test_other_video_takes_most_similar_reference_frame(reference_root):
    world = scene()
    ref_frames = {0.0: view(world, 300), 4.0: view(world, 600)}
    z = zone(reference_video=REF, keyframes=[ZoneKeyframe(time_s=4.0, polygon=SHIFTED)])
    pos = ZonePositioner(
        MotionSettings(),
        False,  # камера неподвижна, но зона размечена на нескольких кадрах эталона
        None,
        source=reference_root / "camera_1" / "other.mp4",
        reference_root=reference_root,
        read_reference=lambda path, sec: ref_frames.get(sec),
    )
    # кадр похож на 4-ю секунду эталона (сдвиг 20 px) — берётся её контур
    near4 = pos.update(view(world, 620), 0.0, [z])[1]
    assert near4[0][0] * W == pytest.approx(SHIFTED[0][0] * W - 20, abs=3)
    # секунда обработки не важна: кадр похож на начало эталона — основной контур
    near0 = pos.update(view(world, 310), 4.0, [z])[1]
    assert near0[0][0] * W == pytest.approx(SQUARE[0][0] * W - 10, abs=3)
    assert near0[0][1] * H == pytest.approx(SQUARE[0][1] * H, abs=3)
    assert pos.stats.reference == 2


def test_reference_video_itself_uses_seconds(reference_root):
    z = zone(reference_video=REF, keyframes=[ZoneKeyframe(time_s=10, polygon=SHIFTED)])

    def fail(*_):
        raise AssertionError("эталон не должен читаться")

    pos = ZonePositioner(
        None,
        False,
        None,
        source=reference_root / REF,
        reference_root=reference_root,
        read_reference=fail,
    )
    got = pos.update(np.zeros((H, W, 3), np.uint8), 5.0, [z])[1]
    assert got[0] == pytest.approx((0.225, 0.5))  # середина между основным и поправкой


def test_static_zone_on_other_video_keeps_base_contour(reference_root):
    def fail(*_):
        raise AssertionError("для неподвижной камеры без поправок кадры не сравниваются")

    pos = ZonePositioner(
        None,
        False,
        None,
        source=reference_root / "x.mp4",
        reference_root=reference_root,
        read_reference=fail,
    )
    z = zone(reference_video=REF, reference_time_s=7.0)
    assert pos.update(np.zeros((H, W, 3), np.uint8), 0.0, [z])[1] == SQUARE
    # эталон с поправками на чужом видео, но кадр не найден — основной контур, а не секунды
    z2 = zone(reference_video=REF, keyframes=[ZoneKeyframe(time_s=1.0, polygon=SHIFTED)])
    pos2 = ZonePositioner(
        None,
        False,
        None,
        source=reference_root / "x.mp4",
        reference_root=reference_root,
        read_reference=lambda *_: None,
    )
    assert pos2.update(np.zeros((H, W, 3), np.uint8), 5.0, [z2])[1][0] == pytest.approx(SQUARE[0])


# ---------------------------------------------------------------- холст с перетаскиванием точек
def test_canvas_value_parsed_and_clamped():
    ev = parse_value({"points": [[0.2, 0.3], [1.4, -0.1], ["0.5", 0.5]], "event": "ab-3"})
    assert ev == ("ab-3", [(0.2, 0.3), (1.0, 0.0), (0.5, 0.5)])
    assert parse_value(None) is None
    assert parse_value({"points": [[0.1, 0.1]]}) is None  # без id события — не действие
    assert parse_value({"points": [["x", 1]], "event": "e"}) is None
    assert parse_value({"points": [], "event": "e"}) == ("e", [])  # удалили все точки


def test_canvas_image_is_jpeg_data_url():
    url = image_data_url(np.zeros((40, 60, 3), np.uint8))
    assert url.startswith("data:image/jpeg;base64,") and len(url) > 100
