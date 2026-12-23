"""Окно «Изменить сотрудника» и настройки, сохраняемые со страницы «Настройки»."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from src.core.settings import load_settings, save_user_settings
from src.storage.database import Database, EmployeeRepository


def test_employee_update_from_edit_dialog(tmp_settings):
    """Имя, должность и согласие меняются одной операцией; согласие нельзя снять при шаблонах."""
    repo = EmployeeRepository(Database.from_settings(tmp_settings), tmp_settings)
    b = repo.create("Петров", "слесарь", "Согласие №5", "2026-01-10")
    with pytest.raises(ValueError, match="пустым"):
        repo.update(b.id, "  ")
    repo.update(b.id, " Петров П. П. ", "электромонтёр", "Согласие №5", "2026-01-10")
    e = repo.get(b.id)
    assert (e.name, e.position) == ("Петров П. П.", "электромонтёр")
    assert e.consent_reference == "Согласие №5" and e.consent_date == "2026-01-10"
    repo.add_template(b.id, "sface", np.ones(8, dtype=np.float32), 0.9)
    with pytest.raises(ValueError, match="шаблоны лица"):
        repo.update(b.id, "Петров П. П.", consent_reference="")
    repo.delete_templates(b.id)
    repo.update(b.id, "Петров П. П.", consent_reference="")
    e = repo.get(b.id)
    assert e.consent_reference is None and e.consent_date is None


def test_user_settings_override_and_validation(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("recognition:\n  model: arcface\n", encoding="utf-8")
    assert load_settings(cfg).recognition.model == "arcface"
    s = save_user_settings({"recognition": {"model": "sface", "strategy": "on_entry"}}, cfg)
    assert s.recognition.model == "sface" and s.recognition.strategy == "on_entry"
    user = tmp_path / "user_settings.yaml"
    before = user.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        save_user_settings({"recognition": {"strategy": "nonsense"}}, cfg)
    assert user.read_text(encoding="utf-8") == before  # ошибочные настройки не записаны
    assert yaml.safe_load(before)["recognition"]["model"] == "sface"
    assert "model: arcface" in cfg.read_text(encoding="utf-8")  # config.yaml не тронут


def test_old_identification_settings_are_ignored(tmp_path):
    """Секция identification (распознавание по номеру, удалено в 0.6.0) не мешает загрузке."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "identification:\n  method: badge\n  badge:\n    min_length: 3\n", encoding="utf-8"
    )
    s = load_settings(cfg)
    assert not hasattr(s, "identification")
