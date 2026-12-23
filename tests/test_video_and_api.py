"""VideoProcessor (прореживание по времени, разрешения) и REST API (без нейросетей)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from src.core.pipeline import is_no_signal_frame
from src.core.settings import VideoSettings
from src.core.video_processor import VideoProcessor, VideoSourceError


def make_video(path, fps=25, seconds=4, size=(320, 240)):
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(fps * seconds)):
        img = np.full((h, w, 3), 30, np.uint8)
        cv2.putText(img, str(i), (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        writer.write(img)
    writer.release()
    return path


@pytest.mark.parametrize("process_fps,src_fps", [(5, 25), (5, 30), (10, 30)])
def test_sampling_by_timestamps(tmp_path, process_fps, src_fps):
    path = make_video(tmp_path / "v.mp4", fps=src_fps, seconds=4)
    vp = VideoProcessor(VideoSettings(source=str(path), process_fps=process_fps))
    frames = list(vp.frames())
    vp.release()
    assert len(frames) == pytest.approx(4 * process_fps, abs=1)
    times = [f.timestamp_s for f in frames]
    assert np.allclose(np.diff(times), 1 / process_fps, atol=1 / src_fps + 1e-6)
    assert frames[0].time_type == "video_position" and frames[0].wall_time is None


@pytest.mark.parametrize("size", [(320, 240), (640, 360), (1920, 1080)])
def test_different_resolutions(tmp_path, size):
    path = make_video(tmp_path / "r.mp4", seconds=1, size=size)
    vp = VideoProcessor(VideoSettings(source=str(path), process_fps=5))
    fr = next(vp.frames())
    vp.release()
    assert (fr.width, fr.height) == size
    assert (vp.info.width, vp.info.height) == size


def test_start_time_gives_real_timestamps(tmp_path):
    path = make_video(tmp_path / "s.mp4", seconds=2)
    vp = VideoProcessor(
        VideoSettings(source=str(path), process_fps=5, start_time="2026-01-01T12:00:00Z")
    )
    frames = list(vp.frames())
    vp.release()
    assert frames[0].time_type == "video_derived"
    assert frames[5].wall_time.isoformat().startswith("2026-01-01T12:00:01")


def test_missing_and_unsupported_sources(tmp_path):
    with pytest.raises(VideoSourceError):
        VideoProcessor(VideoSettings(source=str(tmp_path / "nope.mp4")))
    bad = tmp_path / "x.txt"
    bad.write_text("x")
    with pytest.raises(VideoSourceError):
        VideoProcessor(VideoSettings(source=str(bad)))


def test_no_signal_frame_detection():
    assert is_no_signal_frame(np.zeros((720, 1280, 3), np.uint8))
    assert is_no_signal_frame(np.full((720, 1280, 3), (255, 0, 0), np.uint8))  # «синий экран»
    noisy = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    assert not is_no_signal_frame(noisy)


# ---------------------------------------------------------------- API
@pytest.fixture
def client(tmp_settings, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import src.core.services as services
    from src.api.main import app

    monkeypatch.setattr(services, "_CTX", services.AppContext(tmp_settings))
    return TestClient(app)


ZONE = {
    "zone_id": 1,
    "name": "Демо-зона A",
    "camera_id": 1,
    "polygon": [[0.2, 0.3], [0.7, 0.3], [0.8, 0.8], [0.15, 0.85]],
    "allowed_employee_ids": [1, 3, 5],
    "dwell_threshold_seconds": 3,
    "active": True,
}


def test_api_zone_crud(client):
    assert client.post("/zones", json=ZONE).status_code == 201
    assert client.post("/zones", json=ZONE).status_code == 409
    bad = {**ZONE, "zone_id": 2, "polygon": [[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]]}
    assert client.post("/zones", json=bad).status_code == 422
    upd = client.put("/zones/1", json={**ZONE, "dwell_threshold_seconds": 5})
    assert upd.status_code == 200 and upd.json()["dwell_threshold_seconds"] == 5
    assert len(client.get("/zones").json()) == 1
    assert client.delete("/zones/1").status_code == 204
    assert client.delete("/zones/1").status_code == 404


def test_api_employees_and_consent(client):
    r = client.post("/employees", json={"name": "Сотрудник 1"})
    assert r.status_code == 201
    emp_id = r.json()["id"]
    up = client.post(
        f"/employees/{emp_id}/faces",
        files=[("files", ("a.jpg", b"123", "image/jpeg"))],
        data={"consent_confirmed": "false"},
    )
    assert up.status_code == 403
    up = client.post(
        f"/employees/{emp_id}/faces",
        files=[("files", ("a.jpg", b"123", "image/jpeg"))],
        data={"consent_confirmed": "true"},
    )
    assert up.status_code == 403  # в карточке нет реквизитов согласия
    assert client.delete(f"/employees/{emp_id}").status_code == 204
    assert client.get("/employees").json() == []


def test_api_events_and_process_validation(client):
    assert client.get("/events").json() == []
    assert client.get("/events", params={"format": "csv"}).status_code == 200
    assert client.post("/process", data={"params": json.dumps({})}).status_code == 400
    assert client.get("/jobs/unknown").status_code == 404
    assert client.get("/health").json()["status"] == "ok"
