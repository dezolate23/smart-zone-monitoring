"""Наблюдение за обработкой камер: живой канал конвейера и состояние камеры (LiveState)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from src.core.pipeline import Pipeline, PipelineOptions
from src.core.services import Job, LiveState
from src.storage.database import Database
from src.storage.event_logger import day_counts, query_events, summarize_entries
from src.storage.models import EventRecord
from src.zones.zone_manager import ZoneManager
from tests.test_zone_motion import StubDetector, make_panning_video, scene, zone


def test_pipeline_live_reports_person_in_zone(tmp_settings, tmp_path):
    video = tmp_path / "pan.mp4"
    make_panning_video(video, scene(), seconds=3)
    tmp_settings.output.transcode_h264 = False
    tmp_settings.output.save_frames = False
    zm = ZoneManager(tmp_path / "zones.yaml")
    zm.upsert(zone(dwell_threshold_seconds=0.5))
    opts = PipelineOptions.from_settings(
        tmp_settings, recognition_enabled=False, motion_compensation="off"
    )
    opts.recognition_enabled = False
    calls: list[dict] = []
    res = Pipeline(
        tmp_settings, opts, zone_manager=zm, db=Database.from_settings(tmp_settings),
        detector=StubDetector((340.0, 200.0, 460.0, 560.0)), output_dir=tmp_path / "out",
    ).run(str(video), camera_id=1, live=calls.append, live_frame_interval_s=0.0)  # fmt: skip
    assert calls and len(calls) == res.stats["frames_processed"]
    # человек стоит в зоне: после подтверждения входа он «сейчас в зоне»
    inside = [c for c in calls if c["inside"]]
    assert inside and inside[-1]["inside"][0]["zone_id"] == 1
    assert inside[-1]["inside"][0]["zone"] == "Z"
    # каждое событие пришло ровно один раз
    streamed = [e["event_id"] for c in calls for e in c["new_events"]]
    assert streamed == [e["event_id"] for e in res.events]
    assert all(c["frame"] is not None for c in calls)  # интервал 0 — кадр на каждом шаге
    assert calls[-1]["frame"].shape[:2] == (720, 1280)


def test_pipeline_live_signals_entry_before_dwell(tmp_settings, tmp_path):
    """Красная эмблема и запись в журнал — в первый же кадр в зоне, не дожидаясь порога."""
    video = tmp_path / "pan.mp4"
    make_panning_video(video, scene(), seconds=3)
    tmp_settings.output.transcode_h264 = False
    tmp_settings.output.save_frames = False
    zm = ZoneManager(tmp_path / "zones.yaml")
    zm.upsert(zone(dwell_threshold_seconds=60.0))  # порог больше длины видео
    opts = PipelineOptions.from_settings(
        tmp_settings, recognition_enabled=False, motion_compensation="off"
    )
    opts.recognition_enabled = False
    db = Database.from_settings(tmp_settings)
    calls: list[dict] = []
    res = Pipeline(
        tmp_settings, opts, zone_manager=zm, db=db,
        detector=StubDetector((340.0, 200.0, 460.0, 560.0)), output_dir=tmp_path / "out",
    ).run(str(video), camera_id=1, live=calls.append, live_frame_interval_s=1.0)  # fmt: skip
    kinds = [e["event_type"] for e in res.events]
    assert kinds == ["zone_intrusion"]  # подтверждения нет (порог 60 с), а сигнал есть
    first = res.events[0]
    # распознавание выключено — допуск не подтверждён (предварительный статус)
    assert first["access_status"] in ("unknown", "uncertain")
    assert first["details"]["preliminary"] is True
    assert calls[0]["inside"] and calls[0]["inside"][0]["confirmed"] is False
    # вход без подтверждённого допуска — нарушение сразу, не дожидаясь порога зоны
    assert res.stats["zone_intrusion_events"] == 1 and res.stats["violations"] == 1
    assert res.stats["violations_confirmed"] == 0
    # в журнале (БД) — тоже, и сводка за сегодня его видит
    assert [r["event_type"] for r in query_events(db, camera_id=1)] == ["zone_intrusion"]
    day = day_counts(db, camera_id=1)
    assert day["entries"] == 1 and day["violations"] == 1
    assert day["last_entry_at"] is not None
    assert day_counts(db, camera_id=2)["entries"] == 0
    # запуск прежней версии (без zone_intrusion): вход считается по zone_enter
    with db.session() as s:
        old = EventRecord(
            event_id="old-1", dedup_key="old-1", run_id="old-run", time_type="video_position",
            video_position_s=1.0, camera_id=1, zone_id=1, track_id=9, event_type="zone_enter",
            access_status="denied", zone_method="bottom_center", tracker="bytetrack",
        )  # fmt: skip
        s.add(old)
        s.commit()
    assert day_counts(db, camera_id=1)["entries"] == 2
    assert day_counts(db, camera_id=1)["violations"] == 2
    assert day_counts(db, camera_id=1, day=date.today() - timedelta(days=1))["entries"] == 0


def test_live_state_counts_entries_and_keeps_jpeg():
    live = LiveState()
    img = np.zeros((1080, 1920, 3), np.uint8)
    ev = {"run_id": "r", "zone_id": 1}
    entry = {**ev, "track_id": 1, "event_type": "zone_intrusion", "access_status": "unknown"}
    ok = {**ev, "track_id": 2, "event_type": "zone_intrusion", "access_status": "allowed"}
    live.update({"t": 1.0, "inside": [{"zone_id": 1}], "new_events": [entry], "frame": img})
    assert live.alarm and live.entries == 1 and live.violations == 1  # нарушение сразу
    assert live.frame_jpeg[:2] == b"\xff\xd8"  # JPEG, уменьшенный до 960 px
    live.update({"t": 5.0, "inside": [], "new_events": [ok, {**ev, "event_type": "zone_exit"}]})
    assert live.alarm  # человек уже вышел, но эмблема держится несколько секунд
    assert live.entries == 2 and live.violations == 1 and live.last_entry is ok
    live.alarm_until = 0.0
    assert not live.alarm
    assert len(live.events) == 3
    assert live.frame_jpeg is not None  # кадр без нового остаётся прежним


def test_violation_cleared_when_person_recognized_with_permit():
    """Вошёл неопознанным, через секунду узнан сотрудник с допуском — это не нарушение."""
    base = {"run_id": "r", "zone_id": 1, "track_id": 7}
    rows = [
        {**base, "event_type": "zone_intrusion", "access_status": "uncertain"},
        {**base, "event_type": "access_status_changed", "access_status": "allowed"},
        {**base, "track_id": 8, "event_type": "zone_intrusion", "access_status": "denied"},
        {**base, "track_id": 8, "event_type": "zone_dwell_confirmed", "access_status": "denied"},
        # другой запуск без zone_intrusion (прежняя версия): вход по zone_enter
        {"run_id": "old", "zone_id": 1, "track_id": 1, "event_type": "zone_enter",
         "access_status": "unknown"},
        {"run_id": "old", "zone_id": 1, "track_id": 1, "event_type": "zone_dwell_confirmed",
         "access_status": "unknown"},
    ]  # fmt: skip
    summary = summarize_entries(rows)
    assert summary["entries"] == 3 and summary["violations"] == 2
    assert [r["track_id"] for r in summary["violation_rows"]] == [8, 1]


def test_job_public_hides_live_state():
    job = Job("j", "v.mp4", {}, live=LiveState())
    assert "live" not in job.public() and "cancel" not in job.public()
    assert job.active
    job.status = "done"
    assert not job.active
