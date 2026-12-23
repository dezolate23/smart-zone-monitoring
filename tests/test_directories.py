"""Справочники 0.5.0: камеры, виды допусков, допуски со сроками, зоны в БД, перенос из YAML."""

from __future__ import annotations

from datetime import date

import pytest
import yaml

from src.access.access_control import AccessControlManager
from src.access.permits import PermitIndex, permit_status
from src.core.types import AccessStatus, RecognitionResult, RecognitionStatus
from src.storage.database import Database, EmployeeRepository
from src.storage.directories import (
    CameraRepository,
    DirectoryError,
    OrgRepository,
    PermitRepository,
    migrate_directories,
)
from src.storage.models import Camera
from src.zones.zone_manager import ZoneManager

DAY = date(2026, 11, 8)


def worker(emp: int) -> RecognitionResult:
    return RecognitionResult(1, RecognitionStatus.RECOGNIZED, emp, f"Сотрудник {emp}", 0.9)


@pytest.fixture
def db(tmp_settings) -> Database:
    return Database.from_settings(tmp_settings)


# ---------------------------------------------------------------- сроки допусков
@pytest.mark.parametrize(
    ("vf", "vt", "expected"),
    [
        ("2026-01-01", "2027-06-01", "valid"),
        ("2026-01-01", None, "valid"),  # бессрочно
        ("2026-01-01", "2026-11-20", "expiring"),  # меньше 30 дней
        ("2026-01-01", "2026-11-08", "expiring"),  # последний день ещё действует
        ("2025-01-01", "2026-11-07", "expired"),
        ("2026-12-01", "2027-12-01", "not_started"),
        (None, None, "valid"),
    ],
)
def test_permit_status(vf, vt, expected):
    assert permit_status(vf, vt, DAY) == expected


# ---------------------------------------------------------------- решение о допуске
@pytest.fixture
def permits() -> PermitIndex:
    # вид 10 — электробезопасность, вид 20 — работы на высоте
    return PermitIndex(
        periods={
            1: {10: [("2026-01-01", "2027-01-01")], 20: [("2025-01-01", "2026-10-01")]},
            2: {10: [("2024-01-01", "2025-01-01"), ("2025-01-01", "2027-01-01")]},  # продлён
            3: {10: [("2024-01-01", "2025-01-01")]},  # истёк
        },
        type_names={10: "Электробезопасность", 20: "Работы на высоте"},
    )


def test_permit_zone_allows_valid_and_renewed(square_zone, permits):
    zone = square_zone.model_copy(update={"required_permit_ids": [10], "allowed_employee_ids": []})
    acm = AccessControlManager(permits, today=DAY)
    for emp in (1, 2):
        d = acm.evaluate(worker(emp), zone)
        assert d.status == AccessStatus.ALLOWED and d.reason == "permits_valid"


def test_permit_zone_denies_expired_and_missing(square_zone, permits):
    zone = square_zone.model_copy(update={"required_permit_ids": [10], "allowed_employee_ids": []})
    acm = AccessControlManager(permits, today=DAY)
    expired = acm.evaluate(worker(3), zone)
    assert expired.status == AccessStatus.DENIED and expired.reason == "permit_expired"
    assert "Электробезопасность" in expired.detail and expired.needs_review
    missing = acm.evaluate(worker(4), zone)
    assert missing.status == AccessStatus.DENIED and missing.reason == "permit_missing"


def test_all_required_permits_needed(square_zone, permits):
    zone = square_zone.model_copy(
        update={"required_permit_ids": [10, 20], "allowed_employee_ids": []}
    )
    d = AccessControlManager(permits, today=DAY).evaluate(worker(1), zone)
    assert d.status == AccessStatus.DENIED and "Работы на высоте" in d.detail


def test_allow_list_narrows_permit_zone(square_zone, permits):
    zone = square_zone.model_copy(update={"required_permit_ids": [10], "allowed_employee_ids": [2]})
    acm = AccessControlManager(permits, today=DAY)
    assert acm.evaluate(worker(2), zone).status == AccessStatus.ALLOWED
    d = acm.evaluate(worker(1), zone)  # допуск действует, но нет в списке
    assert d.status == AccessStatus.DENIED and d.reason == "not_in_allow_list"


def test_zone_without_permits_keeps_allow_list(square_zone, permits):
    acm = AccessControlManager(permits, today=DAY)
    assert acm.evaluate(worker(1), square_zone).status == AccessStatus.ALLOWED
    assert acm.evaluate(worker(2), square_zone).status == AccessStatus.DENIED


def test_uncertain_never_allowed_in_permit_zone(square_zone, permits):
    zone = square_zone.model_copy(update={"required_permit_ids": [10]})
    unsure = RecognitionResult(1, RecognitionStatus.UNCERTAIN, None, None, None, reason="no_face")
    assert AccessControlManager(permits).evaluate(unsure, zone).status == AccessStatus.UNCERTAIN


# ---------------------------------------------------------------- репозиторий допусков
def test_permit_repository(db, tmp_settings):
    emps = EmployeeRepository(db, tmp_settings)
    e = emps.create("Петров П. П.")
    repo = PermitRepository(db)
    assert repo.add_typical_types() >= 5
    assert repo.add_typical_types() == 0  # повторно не дублирует
    with pytest.raises(DirectoryError):
        repo.save_type("Работы на высоте")
    height = next(t for t in repo.list_types() if t.name == "Работы на высоте")
    with pytest.raises(DirectoryError):  # окончание раньше начала
        repo.save_permit(e.id, height.id, "У-1", "2026-05-01", "2026-01-01")
    p = repo.save_permit(e.id, height.id, "У-1", date(2026, 1, 1), None)
    assert repo.list_permits(e.id)[0]["valid_to"] is None
    ok = AccessControlManager(repo.index(), today=DAY)
    zone_kwargs = dict(
        zone_id=1, name="Кровля", camera_id=1, polygon=[(0.1, 0.1), (0.9, 0.1), (0.5, 0.9)]
    )
    from src.zones.zone_manager import Zone

    zone = Zone(**zone_kwargs, required_permit_ids=[height.id])
    assert ok.evaluate(worker(e.id), zone).status == AccessStatus.ALLOWED
    repo.save_permit(e.id, height.id, "У-1", "2025-01-01", "2026-01-01", permit_id=p.id)
    late = AccessControlManager(repo.index(), today=DAY)
    assert late.evaluate(worker(e.id), zone).reason == "permit_expired"
    assert repo.delete_type(height.id) == 1  # вместе с выданным допуском
    assert repo.list_permits() == []
    emps.delete(e.id)


# ---------------------------------------------------------------- камеры
def test_camera_repository(db, tmp_path, square_zone):
    backup = tmp_path / "zones.yaml"
    cams = CameraRepository(db, backup)
    from secrets import token_hex

    marker = token_hex(12)
    cams.save(1, "Демо-вход", "Цех 3", f"rtsp://demo:{marker}@camera.example.invalid/1", create=True)
    with pytest.raises(DirectoryError):
        cams.save(1, "Дубль", create=True)
    assert cams.label(1) == "1 · Демо-вход" and cams.label(7) == "Камера 7"
    with pytest.raises(DirectoryError):  # на камере есть зона
        cams.delete(1, [square_zone])
    text = backup.read_text(encoding="utf-8")
    assert "Демо-вход" in text and marker not in text  # пароль камеры в копию не попадает
    cams.delete(1, [])
    assert cams.list() == []


# ---------------------------------------------------------------- подразделения и места (0.6.0)
def test_departments_and_locations(db, tmp_path):
    backup = tmp_path / "zones.yaml"
    cams = CameraRepository(db, backup)
    org = OrgRepository(db, backup, cams)
    shop = org.save_department("  Цех   №2 ", head="Петров")
    assert shop.name == "Цех №2"
    with pytest.raises(DirectoryError):
        org.save_department("Цех №2")  # дубль названия
    boiler = org.save_department("Котельная")
    span = org.save_location(shop.id, "Пролёт Б")
    org.save_location(boiler.id, "Пролёт Б")  # то же название в другом подразделении — можно
    with pytest.raises(DirectoryError):
        org.save_location(shop.id, "Пролёт Б")
    with pytest.raises(DirectoryError):
        org.save_location(999, "Нигде")

    # камера с местом из справочника: текст места — «Подразделение · Место»
    cams.save(2, "Монтаж", "старый текст", create=True, location_id=span.id)
    assert cams.get(2).location_id == span.id and cams.get(2).location == "Цех №2 · Пролёт Б"
    cams.save(2, "Монтаж", "")  # location_id не передан — место не меняется
    assert cams.get(2).location_id == span.id
    with pytest.raises(DirectoryError):
        cams.save(2, "Монтаж", location_id=12345)
    assert org.location_labels()[span.id] == "Цех №2 · Пролёт Б"
    assert org.cameras_at() == {span.id: [2]}

    # переименование подразделения обновляет текст места у камер
    org.save_department("Цех №2 (монтаж)", department_id=shop.id)
    assert cams.get(2).location == "Цех №2 (монтаж) · Пролёт Б"

    # удаление: место с камерой и подразделение с местами — нельзя
    with pytest.raises(DirectoryError):
        org.delete_location(span.id)
    with pytest.raises(DirectoryError):
        org.delete_department(shop.id)
    cams.save(2, "Монтаж", "просто текст", location_id=None)
    assert cams.get(2).location_id is None and cams.get(2).location == "просто текст"
    org.delete_location(span.id)
    org.delete_department(shop.id)
    assert [d.name for d in org.list_departments()] == ["Котельная"]

    data = yaml.safe_load(backup.read_text(encoding="utf-8"))
    assert data["departments"][0]["name"] == "Котельная"
    assert data["departments"][0]["locations"][0]["name"] == "Пролёт Б"


def test_zone_editor_saves_uploaded_video_to_camera_folder(tmp_path):
    from src.ui.views.zones_editor import save_camera_video

    folder = tmp_path / "videos" / "camera_7"
    p = save_camera_video(folder, r"C:\fake\dir\Демо клип.mp4", b"data")
    assert p == folder / "Демо_клип.mp4" and p.read_bytes() == b"data"
    p2 = save_camera_video(folder, "../../evil.mp4", b"x")  # путь из имени файла отбрасывается
    assert p2.parent == folder


def test_departments_restored_from_backup(tmp_settings, tmp_path):
    """Перенос без базы: подразделения, места и место камеры восстанавливаются из резервной копии."""
    backup = tmp_path / "zones.yaml"
    db = Database.from_settings(tmp_settings)
    cams = CameraRepository(db, backup)
    org = OrgRepository(db, backup, cams)
    loc = org.save_location(org.save_department("Склад").id, "Ворота 1")
    cams.save(3, "Ворота", create=True, location_id=loc.id)

    fresh = tmp_settings.model_copy(deep=True)
    fresh.storage.database_url = f"sqlite:///{(tmp_path / 'fresh.db').as_posix()}"
    db2 = Database.from_settings(fresh)
    assert migrate_directories(db2, backup, default_camera_id=1)
    org2 = OrgRepository(db2)
    assert org2.location_labels() == {loc.id: "Склад · Ворота 1"}
    assert CameraRepository(db2).get(3).location_id == loc.id


# ---------------------------------------------------------------- зоны в БД
def test_zone_manager_db_crud_and_hot_reload(db, tmp_path, square_zone):
    backup = tmp_path / "zones.yaml"
    zm = ZoneManager(backup, db=db)
    zm.upsert(square_zone.model_copy(update={"required_permit_ids": [3, 3], "hazard": "Высота"}))
    other = ZoneManager(None, db=db)
    assert other.get(1).required_permit_ids == [3] and other.get(1).hazard == "Высота"
    other.check_interval_s = 0
    zm.upsert(square_zone.model_copy(update={"name": "Изменённая"}))
    assert other.reload_if_changed() and other.get(1).name == "Изменённая"
    assert yaml.safe_load(backup.read_text(encoding="utf-8"))["zones"][0]["name"] == "Изменённая"
    zm.remove_permit_type(3)
    zm.remove_employee(1)
    assert ZoneManager(None, db=db).get(1).allowed_employee_ids == [3]
    assert zm.delete(1)
    assert ZoneManager(None, db=db).list_zones() == []


def test_migration_from_yaml_runs_once(db, tmp_path, square_zone):
    path = tmp_path / "zones.yaml"
    ZoneManager(path).upsert(square_zone.model_copy(update={"camera_id": 4}))
    assert migrate_directories(db, path, default_camera_id=1)
    zm = ZoneManager(path, db=db)
    assert zm.get(1).allowed_employee_ids == [1, 3]
    with db.session() as s:
        assert {c.id for c in s.query(Camera)} == {1, 4}  # камера по умолчанию и камера зоны
    zm.delete(1)
    ZoneManager(path).upsert(square_zone)  # зона снова в YAML (например, старая копия)
    assert not migrate_directories(db, path, default_camera_id=1)  # повторно не переносит
    assert ZoneManager(path, db=db).list_zones() == []


def test_table_grid_keeps_whole_words():
    """Таблицы справочников: колонки не уже самого длинного слова, пиктограммы — по содержимому."""
    from src.ui.views.rows import TABLE_CSS, grid_template

    assert grid_template([0.4, 2.0, 0.9], ["№", "Подразделение", ""]) == (
        "minmax(min-content, 0.4fr) minmax(min-content, 2.0fr) max-content"
    )
    assert "subgrid" in TABLE_CSS and "word-break: normal" in TABLE_CSS
