"""Допуски сотрудников: проверка срока действия на дату (без обращения к БД)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

# сколько дней до окончания срока допуск считается «истекает скоро»
EXPIRING_DAYS = 30

PERMIT_STATUS_RU = {
    "valid": "🟢 действует",
    "expiring": "🟡 скоро истекает",
    "expired": "🔴 истёк",
    "not_started": "⚪ ещё не действует",
}


def permit_status(
    valid_from: str | None, valid_to: str | None, day: date, warn_days: int = EXPIRING_DAYS
) -> str:
    """valid | expiring | expired | not_started. Даты — строки ГГГГ-ММ-ДД, None — без ограничения."""
    d = day.isoformat()
    if valid_from and d < valid_from:
        return "not_started"
    if valid_to and d > valid_to:
        return "expired"
    if valid_to and valid_to <= (day + timedelta(days=warn_days)).isoformat():
        return "expiring"
    return "valid"


def is_valid_on(valid_from: str | None, valid_to: str | None, day: date) -> bool:
    return permit_status(valid_from, valid_to, day) in ("valid", "expiring")


@dataclass
class PermitIndex:
    """Снимок допусков: сотрудник → вид допуска → сроки (у сотрудника может быть несколько
    удостоверений одного вида, например старое и продлённое — достаточно одного действующего)."""

    periods: dict[int, dict[int, list[tuple[str | None, str | None]]]] = field(default_factory=dict)
    type_names: dict[int, str] = field(default_factory=dict)

    def check(
        self, employee_id: int, required: list[int], day: date
    ) -> tuple[list[int], list[int]]:
        """Возвращает (виды, которых нет вовсе; виды, которые есть, но не действуют на дату)."""
        held = self.periods.get(employee_id, {})
        missing, invalid = [], []
        for t in required:
            spans = held.get(t)
            if not spans:
                missing.append(t)
            elif not any(is_valid_on(f, to, day) for f, to in spans):
                invalid.append(t)
        return missing, invalid

    def name(self, permit_type_id: int) -> str:
        return self.type_names.get(permit_type_id, f"вид допуска #{permit_type_id}")
