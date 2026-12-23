"""Ручные поправки контура зоны (ключевые кадры) и компенсация движения камеры."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine, inspect, text

from src.core.settings import MotionSettings
from src.core.types import Detection
from src.storage.database import Database
from src.storage.directories import CameraRepository
from src.zones.zone_manager import Zone, ZoneKeyframe, ZoneManager
from src.zones.zone_motion import MotionEstimator, ZonePositioner, transform_points

SQUARE = [(0.2, 0.5), (0.45, 0.5), (0.45, 0.85), (0.2, 0.85)]
W, H = 1280, 720


def scene(width=2200, height=900, seed=0) -> np.ndarray:
    """Сцена с множеством углов и пятен — на ней ORB находит особые точки."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 110, np.uint8)
    for _ in range(900):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        w, h = int(rng.integers(8, 60)), int(rng.integers(8, 60))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        else:
            cv2.circle(img, (x, y), w // 2, color, -1)
    return img


def view(world: np.ndarray, dx: int, dy: int = 0) -> np.ndarray:
    """Кадр камеры, сдвинутой на (dx, dy): сцена смещается в кадре на (−dx, −dy)."""
    return world[dy : dy + H, dx : dx + W].copy()


# ---------------------------------------------------------------- ключевые кадры
def test_polygon_at_interpolates_between_keyframes():
    shifted = [(x + 0.2, y) for x, y in SQUARE]
    z = Zone(
        zone_id=1,
        name="Z",
        camera_id=1,
        polygon=SQUARE,
        reference_time_s=0,
        keyframes=[ZoneKeyframe(time_s=10, polygon=shifted)],
    )
    assert z.polygon_at(0) == SQUARE
    mid = z.polygon_at(5)
    assert mid[0] == pytest.approx((0.3, 0.5))
    assert z.polygon_at(25) == shifted  # после последней поправки — как в ней
    assert z.polygon_at(-1) == SQUARE


def test_polygon_at_with_different_vertex_count_takes_nearest():
    tri = [(0.1, 0.1), (0.5, 0.1), (0.3, 0.4)]
    z = Zone(
        zone_id=1,
        name="Z",
        camera_id=1,
        polygon=SQUARE,
        keyframes=[ZoneKeyframe(time_s=10, polygon=tri)],
    )
    assert z.polygon_at(4) == SQUARE
    assert z.polygon_at(6) == tri


def test_keyframes_sorted_deduplicated_and_reference_merged():
    a = [(x, y - 0.1) for x, y in SQUARE]
    b = [(x + 0.1, y) for x, y in SQUARE]
    z = Zone(
        zone_id=1,
        name="Z",
        camera_id=1,
        polygon=SQUARE,
        reference_time_s=2.0,
        keyframes=[
            ZoneKeyframe(time_s=9, polygon=a),
            ZoneKeyframe(time_s=4, polygon=a),
            ZoneKeyframe(time_s=9, polygon=b),  # та же секунда — побеждает последняя
            ZoneKeyframe(time_s=2, polygon=b),  # секунда опорного кадра — заменяет основной контур
        ],
    )
    assert [kf.time_s for kf in z.keyframes] == [4, 9]
    assert z.keyframes[1].polygon == b
    assert z.polygon == b
    assert [t for t, _ in z.anchors()] == [2.0, 4, 9]


def test_keyframe_polygon_validated():
    with pytest.raises(ValueError):
        ZoneKeyframe(time_s=1, polygon=[(0, 0), (1, 1)])
    with pytest.raises(ValueError):
        ZoneKeyframe(time_s=-1, polygon=SQUARE)


def test_keyframes_persist_in_db_and_yaml(tmp_settings, tmp_path):
    db = Database.from_settings(tmp_settings)
    zm = ZoneManager(tmp_path / "zones.yaml", db=db)
    zm.upsert(
        Zone(
            zone_id=3,
            name="Z",
            camera_id=1,
            polygon=SQUARE,
            reference_time_s=8.342,
            keyframes=[ZoneKeyframe(time_s=12.5, polygon=[(x, y - 0.1) for x, y in SQUARE])],
        )
    )
    again = ZoneManager(None, db=db).get(3)
    assert again.reference_time_s == pytest.approx(8.342)
    assert [kf.time_s for kf in again.keyframes] == [12.5]
    assert again.keyframes[0].polygon[0] == pytest.approx((0.2, 0.4))
    from_yaml = ZoneManager(tmp_path / "zones.yaml").get(3)  # резервная копия тоже полная
    assert from_yaml.keyframes[0].time_s == 12.5


def test_camera_follow_motion_flag(tmp_settings):
    cams = CameraRepository(Database.from_settings(tmp_settings))
    cams.save(5, "Переносная", follow_motion=True, create=True)
    assert cams.follows_motion(5)
    cams.save(5, "Переносная (переименована)")  # без параметра признак не меняется
    assert cams.follows_motion(5)
    cams.save(5, "Переносная", follow_motion=False)
    assert not cams.follows_motion(5)
    assert not cams.follows_motion(99)


def test_migration_adds_motion_columns(tmp_path):
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    eng = create_engine(url)
    with eng.begin() as c:  # схема 0.5.x: без новых столбцов
        c.execute(
            text(
                "CREATE TABLE cameras (id INTEGER PRIMARY KEY, name VARCHAR(100), "
                "location VARCHAR(200), source TEXT, active INTEGER, note VARCHAR(300), "
                "created_at DATETIME)"
            )
        )
        c.execute(
            text(
                "CREATE TABLE zones (zone_id INTEGER PRIMARY KEY, name VARCHAR(100), "
                "camera_id INTEGER, polygon JSON, allowed_employee_ids JSON, "
                "required_permit_ids JSON, hazard VARCHAR(150), responsible VARCHAR(200), "
                "dwell_threshold_seconds FLOAT, active INTEGER, updated_at DATETIME)"
            )
        )
        c.execute(
            text(
                "INSERT INTO cameras (id, name, location, active, note) "
                "VALUES (1, 'Старая', '', 1, '')"
            )
        )
    eng.dispose()
    db = Database(url)
    cols = {t: {c["name"] for c in inspect(db.engine).get_columns(t)} for t in ("cameras", "zones")}
    assert "follow_motion" in cols["cameras"]
    assert {"reference_time_s", "keyframes", "reference_video"} <= cols["zones"]
    assert not CameraRepository(db).follows_motion(1)  # старые камеры — неподвижные
    Database(url)  # повторно — без ошибок


# ---------------------------------------------------------------- оценка движения
@pytest.mark.parametrize("model", ["affine", "homography"])
@pytest.mark.parametrize("matcher", ["flann", "bf"])
def test_estimator_recovers_camera_shift(model, matcher):
    world = scene()
    est = MotionEstimator(MotionSettings(model=model, matcher=matcher))
    ref, cur = view(world, 300, 60), view(world, 480, 120)  # камера ушла на (+180, +60)
    m = est.estimate(est.features(ref), est.features(cur))
    assert m is not None and m.inliers >= 20
    moved = transform_points(m.matrix, np.array([[640.0, 360.0], [100.0, 600.0]]))
    assert moved == pytest.approx(np.array([[460.0, 300.0], [-80.0, 540.0]]), abs=2.0)


def test_estimator_rejects_featureless_frame():
    est = MotionEstimator()
    flat = np.full((H, W, 3), 128, np.uint8)
    assert est.estimate(est.features(view(scene(), 0)), est.features(flat)) is None


def test_features_skip_people_boxes():
    est = MotionEstimator()
    box = (200.0, 100.0, 700.0, 600.0)
    f = est.features(view(scene(), 0), [box])
    inside = (
        (f.points[:, 0] > box[0] + 4)
        & (f.points[:, 0] < box[2] - 4)
        & (f.points[:, 1] > box[1] + 4)
        & (f.points[:, 1] < box[3] - 4)
    )
    assert len(f.points) > 100 and not inside.any()


def zone(**kw) -> Zone:
    return Zone(zone_id=1, name="Z", camera_id=1, polygon=SQUARE, **kw)


def test_positioner_follows_camera_and_holds_when_lost():
    world = scene()
    frames = {0.0: view(world, 300), 1.0: view(world, 420), 2.0: view(world, 600)}
    pos = ZonePositioner(MotionSettings(), True, lambda sec: frames.get(sec))
    z = zone()
    for t, dx in ((0.0, 0), (1.0, 120), (2.0, 300)):
        got = pos.update(frames[t], t, [z])[1]
        assert got[0][0] * W == pytest.approx(SQUARE[0][0] * W - dx, abs=3)
        assert got[0][1] * H == pytest.approx(SQUARE[0][1] * H, abs=3)
    lost = pos.update(np.full((H, W, 3), 128, np.uint8), 3.0, [z])[1]  # «картинка пропала»
    assert lost[0][0] * W == pytest.approx(SQUARE[0][0] * W - 300, abs=3)
    assert pos.stats.held == 1 and pos.stats.direct == 3


def test_positioner_uses_keyframe_corrections_with_motion():
    world = scene()
    frames = {0.0: view(world, 300), 4.0: view(world, 500), 2.0: view(world, 400)}
    corrected = [(x + 0.05, y) for x, y in SQUARE]  # на 4-й секунде зону поправили вручную
    z = zone(keyframes=[ZoneKeyframe(time_s=4.0, polygon=corrected)])
    pos = ZonePositioner(MotionSettings(), True, lambda sec: frames.get(sec))
    at4 = pos.update(frames[4.0], 4.0, [z])[1]
    assert at4[0][0] == pytest.approx(corrected[0][0], abs=0.004)
    at2 = pos.update(frames[2.0], 2.0, [z])[1]
    # середина: перенос основного контура (−100 px) и поправки (+100 px − 0.05·W) поровну
    expected = ((SQUARE[0][0] * W - 100) + (corrected[0][0] * W + 100)) / 2
    assert at2[0][0] * W == pytest.approx(expected, abs=4)


def test_positioner_without_motion_uses_manual_keyframes_only():
    pos = ZonePositioner(None, False)
    z = zone(keyframes=[ZoneKeyframe(time_s=10, polygon=[(x + 0.2, y) for x, y in SQUARE])])
    assert pos.update(np.zeros((H, W, 3), np.uint8), 5.0, [z])[1][0] == pytest.approx((0.3, 0.5))
    assert not pos.is_dynamic([zone()]) and pos.is_dynamic([z])


def test_positioner_stream_uses_first_frame_as_reference():
    world = scene()
    pos = ZonePositioner(MotionSettings(), True, None)  # поток: прочитать кадр по секунде нельзя
    pos.update(view(world, 300), 0.0, [zone(reference_time_s=5.0)])
    got = pos.update(view(world, 360), 0.2, [zone(reference_time_s=5.0)])[1]
    assert got[0][0] * W == pytest.approx(SQUARE[0][0] * W - 60, abs=3)
    assert pos.stats.anchor_frames_missing == [5.0]


# ---------------------------------------------------------------- конвейер целиком
class StubDetector:
    model_name = "stub"
    device = "cpu"

    def __init__(self, box):
        self.box = box

    def detect(self, image):
        return [Detection(bbox=self.box, confidence=0.9, class_id=0)]


def make_panning_video(path, world, seconds=6, fps=10):
    """Камера стоит 2 с, затем за 2 с поворачивается вправо на 320 px и снова стоит."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(seconds * fps):
        t = i / fps
        dx = int(320 * min(1.0, max(0.0, (t - 2.0) / 2.0)))
        writer.write(view(world, 200 + dx))
    writer.release()


@pytest.mark.parametrize("compensation, expect_exit", [("on", True), ("off", False)])
def test_pipeline_zone_follows_panning_camera(tmp_settings, tmp_path, compensation, expect_exit):
    from src.core.pipeline import Pipeline, PipelineOptions

    video = tmp_path / "pan.mp4"
    make_panning_video(video, scene())
    tmp_settings.output.transcode_h264 = False
    tmp_settings.output.save_frames = False
    # человек стоит в кадре неподвижно; ноги (400, 560) внутри зоны (256…576 по x),
    # пока камера не повернулась — потом зона уезжает влево (−64…256) и он снаружи
    box = (340.0, 200.0, 460.0, 560.0)
    zm = ZoneManager(tmp_path / "zones.yaml")
    zm.upsert(zone(dwell_threshold_seconds=0.5))
    db = Database.from_settings(tmp_settings)
    opts = PipelineOptions.from_settings(
        tmp_settings, recognition_enabled=False, motion_compensation=compensation
    )
    opts.recognition_enabled = False
    res = Pipeline(
        tmp_settings, opts, zone_manager=zm, db=db, detector=StubDetector(box),
        output_dir=tmp_path / "out",
    ).run(str(video), camera_id=1)  # fmt: skip
    types = [e["event_type"] for e in res.events]
    assert "zone_enter" in types
    assert ("zone_exit" in types) == expect_exit, types
    motion = res.stats["zone_motion"]
    assert motion["follow_motion"] == (compensation == "on")
    if compensation == "on":
        assert motion["direct"] >= motion["frames"] - 1
        rows = [line for line in (tmp_path / "out").rglob("tracks.jsonl")][0].read_text("utf-8")
        assert '"zones"' in rows  # контуры по кадрам записаны для анализа


def test_pipeline_auto_mode_reads_camera_flag(tmp_settings, tmp_path):
    from src.core.pipeline import Pipeline, PipelineOptions

    video = tmp_path / "pan.mp4"
    make_panning_video(video, scene(), seconds=3)
    tmp_settings.output.transcode_h264 = False
    db = Database.from_settings(tmp_settings)
    CameraRepository(db).save(1, "Поворотная", follow_motion=True, create=True)
    zm = ZoneManager(tmp_path / "zones.yaml")
    zm.upsert(zone())
    opts = PipelineOptions.from_settings(tmp_settings, recognition_enabled=False)
    opts.recognition_enabled = False
    assert opts.motion_compensation == "auto"
    res = Pipeline(
        tmp_settings, opts, zone_manager=zm, db=db,
        detector=StubDetector((340.0, 200.0, 460.0, 560.0)), output_dir=tmp_path / "out",
    ).run(str(video), camera_id=1)  # fmt: skip
    assert res.stats["zone_motion"]["follow_motion"] is True
