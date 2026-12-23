"""Трекинг на синтетических детекциях (веса нейросетей не нужны)."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.settings import TrackingSettings
from src.core.types import Detection
from src.tracking.base_tracker import TrackRegistry
from src.tracking.botsort_tracker import TRACKERS, create_tracker

FPS = 5.0
IMG = np.zeros((720, 1280, 3), dtype=np.uint8)


def settings():
    s = TrackingSettings(track_buffer_seconds=2.0)
    s.botsort.gmc_method = "none"  # GMC на пустом синтетическом кадре не нужен
    return s


def det(x, y, w=80, h=200, conf=0.9):
    return Detection((x, y, x + w, y + h), conf)


@pytest.mark.parametrize("name", TRACKERS)
def test_several_people_get_distinct_stable_ids(name):
    tr = create_tracker(name, settings(), FPS)
    ids_per_frame = []
    for i in range(30):
        dets = [det(100 + 5 * i, 300), det(600 - 5 * i, 300), det(1000, 100 + 3 * i)]
        tracks = tr.update(dets, IMG, i / FPS)
        ids_per_frame.append(sorted(t.track_id for t in tracks))
    stable = ids_per_frame[5:]
    assert all(len(ids) == 3 for ids in stable)
    assert all(ids == stable[0] for ids in stable)


@pytest.mark.parametrize("name", TRACKERS)
def test_short_loss_keeps_identity(name):
    tr = create_tracker(name, settings(), FPS)
    t, track_id = 0.0, None
    for i in range(10):
        tracks = tr.update([det(300 + 4 * i, 300)], IMG, t)
        t += 0.2
        if tracks:
            track_id = tracks[0].track_id
    for _ in range(4):  # 0,8 с без детекций (< буфера 2 с)
        tr.update([], IMG, t)
        t += 0.2
    recovered = []
    for i in range(5):
        recovered = tr.update([det(356 + 4 * i, 300)], IMG, t)
        t += 0.2
    assert recovered and recovered[0].track_id == track_id


@pytest.mark.parametrize("name", TRACKERS)
def test_history_and_timestamps(name):
    tr = create_tracker(name, settings(), FPS)
    for i in range(10):
        tracks = tr.update([det(200 + 10 * i, 300)], IMG, i * 0.2)
    t = tracks[0]
    assert t.last_seen == pytest.approx(1.8)
    assert t.first_seen <= 0.4
    assert len(t.history) >= 8
    assert t.history[-1][2] == pytest.approx(500.0)  # нижняя точка рамки


def test_registry_prune():
    reg = TrackRegistry(retention_seconds=5.0)
    reg.observe(1, det(0, 0), 0.0)
    reg.observe(2, det(0, 0), 4.0)
    assert reg.prune(6.0) == {1}
    assert set(reg.tracks) == {2}


def test_unknown_tracker():
    with pytest.raises(ValueError):
        create_tracker("sort9000", settings(), FPS)
