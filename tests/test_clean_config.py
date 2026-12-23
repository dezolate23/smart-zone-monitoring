"""Проверки первого запуска без рабочих настроек и данных."""
from pathlib import Path

import pytest
import yaml

from src.core import settings


def test_clean_checkout_and_local_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("SZM_CONFIG", raising=False)
    local = tmp_path / "config.yaml"
    monkeypatch.setattr(settings, "DEFAULT_CONFIG", local)
    template = Path(__file__).resolve().parents[1] / "config" / "config.example.yaml"
    example = tmp_path / template.name
    example.write_bytes(template.read_bytes())
    clean = settings.load_settings()
    assert clean.auth.enabled and not clean.recognition.enabled
    assert clean.api.host == "127.0.0.1"
    assert not clean.storage.store_face_photos
    assert not clean.output.save_frames and not clean.output.save_video
    assert not local.exists()
    settings.save_user_settings({"video": {"process_fps": 7}})
    assert settings.load_settings().video.process_fps == 7
    assert example.read_bytes() == template.read_bytes()
    local.write_text("video:\n  camera_id: 42\n", encoding="utf-8")
    assert settings.load_settings().video.camera_id == 42
    assert settings.load_settings().video.process_fps == 7
    monkeypatch.setenv("SZM_CONFIG", str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError):
        settings.load_settings()


def test_templates_have_no_records_or_secrets():
    root = Path(__file__).resolve().parents[1]
    zones = yaml.safe_load((root / "config" / "zones.example.yaml").read_text("utf-8"))
    assert zones == {"zones": [], "cameras": [], "departments": []}
    lines = (root / ".env.example").read_text("utf-8").splitlines()
    values = [line.split("=", 1)[1] for line in lines if line and not line.startswith("#")]
    assert values and not any(value.strip() for value in values)
