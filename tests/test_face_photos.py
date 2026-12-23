"""Фото лица сотрудника: миниатюры, группировка шаблонов по фото, удаление ошибочного фото."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from sqlalchemy import text

from src.recognition.event_enroll import face_thumb, thumb_jpeg
from src.storage.database import Database, EmployeeRepository, _migrate


def _repo(settings) -> EmployeeRepository:
    return EmployeeRepository(Database.from_settings(settings), settings)


def test_thumb_jpeg_is_small_square_jpeg():
    frame = np.full((400, 300, 3), 120, np.uint8)
    rgb = face_thumb(frame, (100, 100, 200, 220))
    data = thumb_jpeg(rgb)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (128, 128, 3)
    assert data[:2] == b"\xff\xd8"  # JPEG


def test_face_photos_group_and_delete(tmp_settings):
    repo = _repo(tmp_settings)
    emp = repo.create("Иванов", consent_reference="Согласие №1", consent_date="2026-01-10")
    other = repo.create("Петров", consent_reference="Согласие №2", consent_date="2026-01-10")
    thumb = thumb_jpeg(np.zeros((160, 160, 3), np.uint8))
    vec = np.ones(8, np.float32)
    # одно фото — шаблоны двух моделей; второе фото; шаблон без фото (до 0.6.0)
    repo.add_template(emp.id, "sface", vec, 0.9, photo_id="aaa", source="ok.jpg", thumb=thumb)
    repo.add_template(emp.id, "auraface", vec, 0.8, photo_id="aaa", source="ok.jpg", thumb=thumb)
    repo.add_template(emp.id, "sface", vec, 0.7, photo_id="bbb", source="wrong.jpg", thumb=thumb)
    repo.add_template(emp.id, "sface", vec, 0.6)
    repo.add_template(other.id, "sface", vec, 0.9, photo_id="aaa", source="x.jpg")

    photos = repo.face_photos(emp.id)
    assert len(photos) == 3
    by_key = {p["key"]: p for p in photos}
    assert by_key["aaa"]["source"] == "ok.jpg"
    assert by_key["aaa"]["models"] == {"sface": 1, "auraface": 1}
    assert by_key["aaa"]["quality"] == pytest.approx(0.9)
    assert by_key["aaa"]["thumb"] == thumb
    assert by_key["bbb"]["source"] == "wrong.jpg"
    legacy = next(p for p in photos if p["key"].startswith("tpl"))
    assert legacy["thumb"] is None and legacy["source"] == ""

    # ошибочное фото удаляется вместе с его шаблоном; остальные на месте
    assert repo.delete_face_photo(emp.id, "bbb") == 1
    assert repo.template_counts()[emp.id] == {"sface": 2, "auraface": 1}
    # общий photo_id у другого сотрудника не задевается
    assert repo.delete_face_photo(emp.id, "aaa") == 2
    assert repo.template_counts()[other.id] == {"sface": 1}
    assert repo.delete_face_photo(emp.id, legacy["key"]) == 1
    assert emp.id not in repo.template_counts()
    assert repo.delete_face_photo(emp.id, "tpl999999") == 0


def test_thumb_encrypted_with_template_key(tmp_settings, monkeypatch):
    fernet = pytest.importorskip("cryptography.fernet")
    monkeypatch.setenv(
        tmp_settings.storage.encryption_key_env, fernet.Fernet.generate_key().decode()
    )
    repo = _repo(tmp_settings)
    assert repo.cipher.enabled
    emp = repo.create("Сидоров", consent_reference="Согласие №3", consent_date="2026-01-10")
    thumb = thumb_jpeg(np.zeros((160, 160, 3), np.uint8))
    repo.add_template(emp.id, "sface", np.ones(8, np.float32), 0.9, photo_id="c1", thumb=thumb)
    with repo.db.session() as s:
        raw = s.execute(text("SELECT thumb FROM face_templates")).scalar_one()
    assert raw != thumb  # в базе — зашифрованной
    assert repo.face_photos(emp.id)[0]["thumb"] == thumb


def test_migrate_adds_photo_columns(tmp_path):
    import sqlite3

    from sqlalchemy import create_engine, inspect

    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.executescript(
        "CREATE TABLE cameras (id INTEGER PRIMARY KEY);"
        "CREATE TABLE employees (id INTEGER PRIMARY KEY);"
        "CREATE TABLE zones (zone_id INTEGER PRIMARY KEY);"
        "CREATE TABLE face_templates (id INTEGER PRIMARY KEY, employee_id INTEGER);"
    )
    con.close()
    engine = create_engine(f"sqlite:///{db.as_posix()}")
    _migrate(engine)
    cols = {c["name"] for c in inspect(engine).get_columns("face_templates")}
    assert {"photo_id", "source", "thumb"} <= cols
    engine.dispose()
