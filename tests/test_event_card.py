"""Карточка события: выбор строки таблицы журнала и признак нарушения."""

from __future__ import annotations

from src.ui.views.event_card import is_violation_event, picked_row


def test_picked_row_by_row_marker_or_cell():
    assert picked_row(None) is None
    assert picked_row({"rows": [], "columns": [], "cells": []}) is None
    assert picked_row({"rows": [3], "cells": []}) == 3
    assert picked_row({"rows": [], "cells": [[5, "Зона"]]}) == 5  # щелчок по ячейке строки
    assert picked_row({"rows": [], "cells": [(2, "Камера")]}) == 2


def test_reason_explains_why_employee_not_recognized():
    from src.ui.views.common import event_reason

    row = {"details": {"access_reason": "no_face", "recognition_reason": "no_face"}}
    assert "Лицо не удалось разглядеть" in event_reason(row)
    assert "шаблона" in event_reason({"details": {"recognition_reason": "empty_gallery"}})
    assert event_reason({"details": {"access_reason": "permit_missing"}}) == "Нет нужного допуска"
    assert event_reason({"details": {"access_detail": "особый случай"}}) == "особый случай"
    assert event_reason({}) == ""


def test_enroll_block_also_for_wrongly_recognized(monkeypatch):
    """Шаблон из видео предлагается и неузнанному, и узнанному неверно (принят за другого)."""
    from types import SimpleNamespace

    import streamlit as st

    from src.ui.views.event_card import _can_enroll, enroll_title

    ctx = SimpleNamespace()
    monkeypatch.setattr(st, "session_state", {"szm_user": SimpleNamespace(is_admin=True)})
    unknown = {"event_type": "zone_intrusion", "run_id": "r", "employee_id": None}
    wrong = {**unknown, "employee_id": 1, "employee_name": "Тестовый сотрудник A"}
    assert _can_enroll(ctx, unknown) and _can_enroll(ctx, wrong)
    assert enroll_title(unknown).startswith("Не узнан?")
    assert enroll_title(wrong).startswith("Узнан неверно?")
    assert not _can_enroll(ctx, {**wrong, "event_type": "zone_exit"})
    assert not _can_enroll(ctx, {**wrong, "run_id": None})
    monkeypatch.setattr(st, "session_state", {"szm_user": SimpleNamespace(is_admin=False)})
    assert not _can_enroll(ctx, unknown)  # справочник сотрудников — только администратор


def test_violation_event_needs_unconfirmed_access():
    assert is_violation_event({"event_type": "zone_intrusion", "access_status": "uncertain"})
    assert not is_violation_event({"event_type": "zone_intrusion", "access_status": "allowed"})
    assert not is_violation_event({"event_type": "zone_exit", "access_status": "denied"})
