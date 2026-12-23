"""Шаблон лица из видео события: моменты выборки и отбор годных лиц."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.core.types import Detection, FaceDetection, FaceQuality
from src.recognition.event_enroll import faces_from_video, sample_times


def test_sample_times_start_at_event_and_stay_inside_video():
    times = sample_times(10.0, duration_s=12.0, window_s=4.0, step_s=0.5)
    assert times[0] == 10.0  # сначала сам момент события
    assert min(times) == 6.0 and max(times) <= 12.0
    assert len(times) == len(set(times))
    near_start = sample_times(0.5, duration_s=30.0, window_s=2.0, step_s=0.5)
    assert min(near_start) == 0.0  # отрицательных моментов нет


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    for i in range(60):  # 6 секунд
        frame = np.full((240, 320, 3), i * 4 % 255, np.uint8)
        out.write(frame)
    out.release()
    return path


class _Persons:
    def detect(self, frame):
        return [Detection(bbox=(100.0, 40.0, 160.0, 220.0), confidence=0.9)]


class _Recognizer:
    """Годное лицо только на чётных секундах — плохие кадры должны отсеяться."""

    def __init__(self):
        self.calls = 0

    def find_face(self, frame, bbox):
        self.calls += 1
        face = FaceDetection(
            bbox=(115.0, 50.0, 145.0, 82.0), score=0.9, landmarks=np.zeros((5, 2), np.float32)
        )
        good = self.calls % 2 == 1
        q = FaceQuality(30.0, 100.0, 0.05, 0.9, 0.8 if good else 0.3, good, "" if good else "x")
        return face, q

    def embed(self, frame, face):
        return np.ones(512, np.float32)


def test_faces_from_video_keeps_only_good_faces(video):
    rec = _Recognizer()
    cands = faces_from_video(video, 3.0, _Persons(), rec, window_s=2.0, step_s=0.5)
    assert rec.calls >= 8
    assert cands and all(c.quality == 0.8 for c in cands)
    assert cands[0].image.shape == (160, 160, 3)
    assert cands[0].embedding.shape == (512,)


def test_faces_from_video_missing_file(tmp_path):
    with pytest.raises(ValueError):
        faces_from_video(tmp_path / "нет.mp4", 1.0, _Persons(), _Recognizer())


def test_enroll_candidates_needs_consent_and_adds_templates(tmp_settings, monkeypatch):
    from src.core import services

    monkeypatch.delenv(tmp_settings.storage.encryption_key_env, raising=False)
    ctx = services.AppContext.__new__(services.AppContext)
    from src.storage.database import Database, EmployeeRepository

    ctx.settings = tmp_settings
    ctx.employees = EmployeeRepository(Database.from_settings(tmp_settings), tmp_settings)
    gallery = {}
    ctx.recognizer = lambda model: SimpleNamespace(set_gallery=lambda g: gallery.update(g=g))
    cands = [SimpleNamespace(embedding=np.ones(512, np.float32), quality=0.8)] * 2
    no_consent = ctx.employees.create("Без согласия")
    with pytest.raises(PermissionError):
        ctx.enroll_candidates(no_consent.id, cands)
    emp = ctx.employees.create("Тестовый сотрудник A", consent_reference="TEST-001", consent_date="2026-12-01")
    assert ctx.enroll_candidates(emp.id, cands) == 2
    assert ctx.employees.template_counts()[emp.id] == {tmp_settings.recognition.model: 2}
    assert len(gallery["g"]) == 1
