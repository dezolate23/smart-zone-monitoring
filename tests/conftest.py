from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.settings import Settings, ZoneSettings  # noqa: E402
from src.zones.zone_manager import Zone  # noqa: E402


@pytest.fixture
def zone_settings() -> ZoneSettings:
    return ZoneSettings(
        dwell_threshold_seconds=3,
        exit_grace_period_seconds=0.5,
        boundary_tolerance_px=5,
        lost_track_timeout_seconds=1.0,
        reassociation_window_seconds=5.0,
    )


@pytest.fixture
def square_zone() -> Zone:
    # квадрат 0.25..0.75 → в кадре 1000×1000 это 250..750 px
    return Zone(
        zone_id=1,
        name="Тестовая",
        camera_id=1,
        polygon=[(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)],
        allowed_employee_ids=[1, 3],
        dwell_threshold_seconds=3,
    )


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    s = Settings()
    s.storage.database_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    s.storage.events_jsonl = str(tmp_path / "events.jsonl")
    s.storage.decisions_jsonl = str(tmp_path / "decisions.jsonl")
    s.storage.faces_dir = str(tmp_path / "faces")
    s.storage.consents_dir = str(tmp_path / "consents")
    s.zones.file = str(tmp_path / "zones.yaml")
    return s
