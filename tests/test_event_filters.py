"""Журнал событий: все входы по камере, фильтры по дате (сегодня, вчера, период), сотруднику и
подразделению сотрудника."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

import pytest
from sqlalchemy import create_engine, inspect, text

from src.storage.database import Database, EmployeeRepository
from src.storage.directories import DirectoryError, OrgRepository
from src.storage.event_logger import (
    day_bounds,
    entry_rows,
    filter_employees,
    period_bounds,
    query_events,
    summarize_entries,
    track_people,
)
from src.storage.models import EventRecord
from src.ui.views.common import event_when
from src.ui.views.event_filters import _period, employee_set

TODAY = datetime.now().date()


def at(day: date, hour: int = 12) -> datetime:
    """Местное время дня → UTC, как created_at в БД."""
    return datetime.combine(day, time(hour)).astimezone().astimezone(timezone.utc)


def add(db: Database, n: int, day: date, **kw) -> None:
    base = dict(
        event_id=f"e{n}", dedup_key=f"e{n}", run_id="r1", time_type="video_position",
        video_position_s=float(n), camera_id=1, zone_id=1, track_id=1,
        event_type="zone_intrusion", access_status="uncertain", zone_method="bottom_center",
        tracker="bytetrack", created_at=at(day),
    )  # fmt: skip
    base.update(kw)
    with db.session() as s:
        s.add(EventRecord(**base))
        s.commit()


@pytest.fixture
def db(tmp_settings) -> Database:
    return Database.from_settings(tmp_settings)


@pytest.fixture
def journal(db) -> Database:
    """Первая камера: сегодня, вчера, неделю назад; камера 2 — сегодня."""
    week = TODAY - timedelta(days=7)
    yesterday = TODAY - timedelta(days=1)
    # сегодня: вход неопознанным, затем на том же треке узнан сотрудник 5
    add(db, 1, TODAY, run_id="today", track_id=3)
    add(db, 2, TODAY, run_id="today", track_id=3, event_type="zone_dwell_confirmed",
        employee_id=5, employee_name="Иванов", access_status="allowed")  # fmt: skip
    add(db, 3, TODAY, run_id="today", track_id=4, employee_id=6, employee_name="Петров",
        access_status="denied")  # fmt: skip
    add(db, 4, yesterday, run_id="yest", employee_id=6, employee_name="Петров",
        access_status="denied")  # fmt: skip
    add(db, 5, yesterday, run_id="yest", event_type="zone_exit", employee_id=6)
    add(db, 6, week, run_id="old", event_type="zone_enter", access_status="unknown")
    add(db, 7, TODAY, run_id="cam2", camera_id=2)
    return db


def test_period_bounds_cover_local_days():
    a, b = period_bounds(TODAY, TODAY - timedelta(days=2))  # порядок дат не важен
    assert a == day_bounds(TODAY - timedelta(days=2))[0]
    assert b == day_bounds(TODAY)[1]


def test_query_events_by_period_and_types(journal):
    start, end = day_bounds()
    today = query_events(journal, camera_id=1, start=start, end=end)
    assert {r["event_id"] for r in today} == {"e1", "e2", "e3"}
    yest = day_bounds(TODAY - timedelta(days=1))
    assert {r["event_id"] for r in query_events(journal, start=yest[0], end=yest[1])} == {
        "e4",
        "e5",
    }
    week = period_bounds(TODAY - timedelta(days=7), TODAY)
    assert len(query_events(journal, camera_id=1, start=week[0], end=week[1])) == 6
    kinds = query_events(journal, event_types=["zone_enter", "zone_exit"])
    assert {r["event_id"] for r in kinds} == {"e5", "e6"}
    assert [r["event_id"] for r in query_events(journal, camera_id=2)] == ["e7"]


def test_camera_entries_across_runs(journal):
    """Журнал камеры: каждый вход один раз, за все запуски, без выходов и подтверждений."""
    rows = query_events(journal, camera_id=1)
    entries = entry_rows(rows)
    # новые вверху; в один момент записи — по позиции в видео, позже — выше
    assert [r["event_id"] for r in entries] == ["e3", "e1", "e4", "e6"]
    assert summarize_entries(rows)["entries"] == len(entries)


def test_employee_filter_uses_later_recognition_on_track(journal):
    rows = query_events(journal, camera_id=1)
    entries = entry_rows(rows)
    assert track_people(rows)[("today", 3)] == 5
    # вход e1 записан неопознанным, но позже на том же треке узнан сотрудник 5
    assert [r["event_id"] for r in filter_employees(entries, [5], rows)] == ["e1"]
    assert {r["event_id"] for r in filter_employees(entries, [6], rows)} == {"e3", "e4"}
    assert filter_employees(entries, [], rows) == []  # фильтр без сотрудников — ничего
    assert filter_employees(entries, None, rows) == entries  # без фильтра — все


def test_employee_set_by_department():
    dept_of = {1: 10, 2: 10, 3: 20, 4: None}
    assert employee_set([], [], dept_of) is None
    assert employee_set([], [10], dept_of) == {1, 2}
    assert employee_set([3], [], dept_of) == {3}
    assert employee_set([1, 3], [10], dept_of) == {1}  # оба условия — пересечение
    assert employee_set([], [30], dept_of) == set()


def test_period_choice():
    assert _period("all", None, TODAY)[:2] == (None, None)
    assert _period("today", None, TODAY)[:2] == day_bounds(TODAY)
    y = TODAY - timedelta(days=1)
    assert _period("yesterday", None, TODAY)[:2] == day_bounds(y)
    start, end, label = _period("range", (TODAY - timedelta(days=3), TODAY), TODAY)
    assert (start, end) == period_bounds(TODAY - timedelta(days=3), TODAY)
    assert label.startswith("с ")
    # пока выбрана только первая дата периода — показываем этот день
    assert _period("range", (y,), TODAY)[:2] == day_bounds(y)


def test_event_when_shows_date_for_video_files():
    row = {"timestamp": None, "video_position_s": 71.5, "created_at": at(TODAY, 9)}
    text_ = event_when(row)
    assert text_.startswith(f"{TODAY:%d.%m.%Y} 09:00:00") and "видео +01:11.50" in text_
    assert event_when({"video_position_s": 2.0}) == "видео +00:02.00 (позиция видео)"


def test_employee_department(db, tmp_settings):
    org = OrgRepository(db)
    shop = org.save_department("Демо-отдел А")
    emps = EmployeeRepository(db, tmp_settings)
    e = emps.create("Иванов", "слесарь", department_id=shop.id)
    assert emps.get(e.id).department_id == shop.id
    with pytest.raises(ValueError, match="Подразделение не найдено"):
        emps.update(e.id, "Иванов", department_id=999)
    with pytest.raises(DirectoryError, match="числятся сотрудники"):
        org.delete_department(shop.id)
    emps.update(e.id, "Иванов", "слесарь")  # без подразделения
    assert emps.get(e.id).department_id is None
    org.delete_department(shop.id)


def test_migration_adds_employee_department(tmp_path):
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    eng = create_engine(url)
    with eng.begin() as c:  # схема до 0.6.0: у сотрудника нет подразделения
        c.execute(
            text(
                "CREATE TABLE employees (id INTEGER PRIMARY KEY, name VARCHAR(200), "
                "position VARCHAR(200), consent_reference VARCHAR(300), "
                "consent_date VARCHAR(40), created_at DATETIME)"
            )
        )
        c.execute(text("INSERT INTO employees (id, name, position) VALUES (1, 'Старый', '')"))
    eng.dispose()
    db = Database(url)
    assert "department_id" in {c["name"] for c in inspect(db.engine).get_columns("employees")}
    with db.session() as s:
        assert s.execute(text("SELECT department_id FROM employees")).scalar() is None
