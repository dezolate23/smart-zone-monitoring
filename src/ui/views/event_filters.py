"""Общие фильтры журнала событий: дата (сегодня, вчера, период), сотрудник, подразделение.

Используются на странице «Журнал событий» и в журнале камеры («Анализ видео» → «Крупно»)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import streamlit as st

from src.core.services import AppContext
from src.storage.event_logger import day_bounds, filter_employees, period_bounds

PERIOD_RU = {"all": "Всё время", "today": "Сегодня", "yesterday": "Вчера", "range": "Период"}


@dataclass
class EventFilter:
    start: datetime | None = None  # UTC, включительно
    end: datetime | None = None  # UTC, не включая
    employee_ids: set[int] | None = None  # None — все, в том числе неузнанные
    label: str = "всё время"

    def query(self) -> dict[str, Any]:
        """Аргументы для query_events."""
        return {"start": self.start, "end": self.end}

    @property
    def by_people(self) -> bool:
        return self.employee_ids is not None

    def people(self, rows: list[dict], context: list[dict] | None = None) -> list[dict]:
        """События выбранных сотрудников (узнанных в самом событии или позже на том же треке)."""
        return filter_employees(rows, self.employee_ids, context)


def _period(choice: str, picked: Any, today: date) -> tuple[datetime | None, datetime | None, str]:
    if choice == "today":
        return (*day_bounds(today), f"сегодня, {today:%d.%m.%Y}")
    if choice == "yesterday":
        day = today - timedelta(days=1)
        return (*day_bounds(day), f"вчера, {day:%d.%m.%Y}")
    if choice == "range":
        days = [d for d in (picked if isinstance(picked, (tuple, list)) else [picked]) if d]
        if days:
            first, last = min(days), max(days)
            text = (
                f"{first:%d.%m.%Y}" if first == last else f"с {first:%d.%m.%Y} по {last:%d.%m.%Y}"
            )
            return (*period_bounds(first, last), text)
    return None, None, "всё время"


def employee_set(
    chosen: list[int], departments: list[int], dept_of: dict[int, int | None]
) -> set[int] | None:
    """Сотрудники под фильтром: выбранные поимённо и/или из выбранных подразделений (оба
    условия вместе — пересечение). Ничего не выбрано — None (все события)."""
    if not chosen and not departments:
        return None
    ids = set(chosen) if chosen else set(dept_of)
    if departments:
        ids = {i for i in ids if dept_of.get(i) in set(departments)}
    return ids


def event_filters(ctx: AppContext, key: str, default: str = "all") -> EventFilter:
    """Фильтры (дата; сотрудник и подразделение); возвращает выбранные условия."""
    today = datetime.now().date()
    employees = ctx.employees.list()
    names = {e.id: e.name for e in employees}
    dept_of = {e.id: e.department_id for e in employees}
    departments = {d.id: d.name for d in ctx.org.list_departments()}

    # дата — своей строкой: четырём кнопкам периода нужно ~410 пикселей ширины
    c1, c2 = st.columns([1.5, 1])
    c3, c4 = st.columns(2)
    choice = (
        c1.segmented_control(
            "Дата",
            list(PERIOD_RU),
            format_func=PERIOD_RU.get,
            default=default,
            key=f"{key}_period",
            help="Сегодня и вчера — местные сутки по часам компьютера. «Период» — с первой по "
            "последнюю выбранную дату включительно.",
        )
        or default
    )
    picked = None
    if choice == "range":
        picked = c2.date_input(
            "Даты периода",
            value=(today - timedelta(days=6), today),
            max_value=today,
            format="DD.MM.YYYY",
            key=f"{key}_range",
        )
    chosen = c3.multiselect(
        "Сотрудник",
        list(names),
        format_func=lambda i: f"{names[i]} (№{i})",
        placeholder="все",
        key=f"{key}_emp",
    )
    deps = c4.multiselect(
        "Подразделение сотрудника",
        list(departments),
        format_func=departments.get,
        placeholder="все",
        help="Подразделение указывается в карточке сотрудника (раздел «Сотрудники»).",
        key=f"{key}_dep",
    )
    start, end, label = _period(choice, picked, today)
    return EventFilter(start, end, employee_set(chosen, deps, dept_of), label)
