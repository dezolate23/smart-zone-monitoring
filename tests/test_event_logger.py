from __future__ import annotations

import json

import numpy as np
import pytest

from src.core.types import AccessStatus, EventType, RecognitionResult, RecognitionStatus, ZoneEvent
from src.storage.database import Database, EmployeeRepository
from src.storage.event_logger import EventLogger, RunContext, query_events


@pytest.fixture
def db(tmp_path):
    return Database(f"sqlite:///{(tmp_path / 'ev.db').as_posix()}")


def make_event(t=5.0, kind=EventType.ZONE_DWELL_CONFIRMED):
    rec = RecognitionResult(7, RecognitionStatus.RECOGNIZED, 4, "Сотрудник 4", 0.91, "arcface")
    return ZoneEvent(
        kind,
        1,
        2,
        7,
        t,
        t,
        "Демо-зона A",
        3.1,
        access_status=AccessStatus.DENIED,
        recognition=rec,
    )


def test_event_saved_to_sqlite_and_jsonl(db, tmp_path):
    lg = EventLogger(db, tmp_path / "e.jsonl", tmp_path / "d.jsonl", tmp_path / "frames")
    ctx = RunContext("run-1", "bottom_center", "bytetrack", "arcface", "best_frame")
    rec = lg.log_event(make_event(), ctx, np.zeros((20, 20, 3), np.uint8))
    assert rec is not None
    assert rec["event_type"] == "zone_dwell_confirmed" and rec["access_status"] == "denied"
    assert rec["employee_id"] == 4 and rec["recognition_confidence"] == 0.91
    assert rec["time_type"] == "video_position" and rec["timestamp"] is None
    assert rec["frame_path"] and rec["frame_path"].endswith(".jpg")
    lines = (tmp_path / "e.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["event_id"] == rec["event_id"]
    rows = query_events(db, zone_id=2)
    assert len(rows) == 1 and rows[0]["tracker"] == "bytetrack"


def test_duplicates_rejected(db, tmp_path):
    lg = EventLogger(db, tmp_path / "e.jsonl", None, None)
    ctx = RunContext("run-1", "center", "botsort", "sface", "on_entry")
    assert lg.log_event(make_event(), ctx) is not None
    assert lg.log_event(make_event(), ctx) is None
    # новый логгер (например, после перезапуска) — дубликат отсекает уникальный ключ БД
    lg2 = EventLogger(db, None, None, None)
    assert lg2.log_event(make_event(), ctx) is None
    assert len(query_events(db)) == 1
    assert lg.log_event(make_event(t=9.0), ctx) is not None


def test_wall_clock_timestamp(db, tmp_path):
    from datetime import datetime, timedelta, timezone

    start = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    ctx = RunContext(
        "run-2",
        "center",
        "bytetrack",
        "arcface",
        "best_frame",
        time_type="video_derived",
        to_wall=lambda t: start + timedelta(seconds=t),
    )
    rec = EventLogger(db, None, None, None).log_event(make_event(t=5.0), ctx)
    assert rec["timestamp"] == "2026-01-01T12:00:05Z"


def test_decision_log_never_contains_embeddings(tmp_path):
    lg = EventLogger(None, None, tmp_path / "d.jsonl", None)
    lg.log_decision({"kind": "face_recognition", "embedding": [0.1, 0.2], "status": "recognized"})
    row = json.loads((tmp_path / "d.jsonl").read_text(encoding="utf-8"))
    assert "embedding" not in row and row["status"] == "recognized"


def test_employee_delete_removes_biometrics(db, tmp_settings, tmp_path):
    repo = EmployeeRepository(db, tmp_settings)
    emp = repo.create("Сотрудник 1", consent_reference="Согласие №1")
    repo.add_template(emp.id, "arcface", np.ones(512, np.float32), 0.9)
    photo_dir = repo.employee_photo_dir(emp.id)
    photo_dir.mkdir(parents=True)
    (photo_dir / "a.jpg").write_bytes(b"x")
    assert len(repo.load_gallery("arcface")) == 1
    assert repo.delete(emp.id)
    assert repo.load_gallery("arcface") == []
    assert not photo_dir.exists()


def test_template_requires_consent(db, tmp_settings):
    repo = EmployeeRepository(db, tmp_settings)
    emp = repo.create("Без согласия")
    with pytest.raises(PermissionError):
        repo.add_template(emp.id, "arcface", np.ones(4, np.float32), 0.9)


def test_encrypted_templates_roundtrip(db, tmp_settings, monkeypatch):
    pytest.importorskip("cryptography")
    from cryptography.fernet import Fernet

    monkeypatch.setenv("SZM_FERNET_KEY", Fernet.generate_key().decode())
    repo = EmployeeRepository(db, tmp_settings)
    emp = repo.create("Шифр", consent_reference="Согласие №2")
    vec = np.arange(8, dtype=np.float32)
    repo.add_template(emp.id, "sface", vec, 0.8)
    gallery = repo.load_gallery("sface")
    np.testing.assert_allclose(gallery[0].templates[0], vec)
