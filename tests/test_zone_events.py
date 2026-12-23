"""Конечный автомат событий на синтетических данных (без нейросетей)."""

from __future__ import annotations

import pytest

from src.core.types import EventType
from src.zones.event_detector import ZoneEventDetector, ZoneObservation, ZoneState

CAM = 1


def obs(track_id, inside, zone_id=1, point=(500.0, 500.0), dwell=3.0):
    return ZoneObservation(track_id, zone_id, inside, point, dwell, "Зона")


def run(fsm, timeline, fps=5.0, track_id=1, zone_id=1, dwell=3.0):
    """timeline: список (длительность_с, inside). Возвращает все события."""
    events, t = [], 0.0
    for duration, inside in timeline:
        for _ in range(int(round(duration * fps))):
            events += fsm.update(CAM, t, [obs(track_id, inside, zone_id, dwell=dwell)]).events
            t += 1.0 / fps
    return events, t


def types(events):
    """Типы событий без мгновенного сигнала zone_intrusion (его проверяют отдельные тесты)."""
    return [e.event_type for e in events if e.event_type != EventType.ZONE_INTRUSION]


def intrusions(events):
    return [e for e in events if e.event_type == EventType.ZONE_INTRUSION]


def test_outside_no_events(zone_settings):
    events, _ = run(ZoneEventDetector(zone_settings), [(10, False)])
    assert events == []


def test_short_stay_below_threshold_no_events(zone_settings):
    events, _ = run(ZoneEventDetector(zone_settings), [(1, False), (2.0, True), (3, False)])
    assert types(events) == []  # вход не засчитан — нарушения нет
    assert len(intrusions(events)) == 1  # но сигнал о входе был сразу


def test_intrusion_signalled_on_first_frame_in_zone(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    events, _ = run(fsm, [(1, False), (0.2, True), (2, False)])  # один кадр в зоне
    (ev,) = events
    assert ev.event_type == EventType.ZONE_INTRUSION
    assert ev.timestamp_s == pytest.approx(1.0, abs=0.01) and ev.detected_at_s == ev.timestamp_s
    assert fsm.state(CAM, 1, 1) == ZoneState.OUTSIDE


def test_intrusion_once_per_entry_despite_flicker(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    # выпадения короче grace (0,5 с) — тот же вход; выход дольше grace — новый вход
    events, _ = run(fsm, [(1, True), (0.2, False), (1, True), (2, False), (1, True)])
    assert [e.timestamp_s for e in intrusions(events)] == pytest.approx([0.0, 4.2], abs=0.01)
    events, _ = run(ZoneEventDetector(zone_settings), [(4, True)] + [(0.2, False), (1, True)] * 3)
    assert len(intrusions(events)) == 1


def test_intrusion_comes_before_confirmation(zone_settings):
    events, _ = run(ZoneEventDetector(zone_settings), [(1, False), (5, True)])
    assert [e.event_type for e in events] == [
        EventType.ZONE_INTRUSION,
        EventType.ZONE_ENTER,
        EventType.ZONE_DWELL_CONFIRMED,
    ]


def test_intrusion_can_be_switched_off(zone_settings):
    zone_settings.immediate_entry_event = False
    events, _ = run(ZoneEventDetector(zone_settings), [(1, False), (5, True)])
    assert intrusions(events) == []
    assert types(events) == [EventType.ZONE_ENTER, EventType.ZONE_DWELL_CONFIRMED]


def test_stay_above_threshold_confirms_once(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    events, _ = run(fsm, [(1, False), (6, True)])
    assert types(events) == [EventType.ZONE_ENTER, EventType.ZONE_DWELL_CONFIRMED]
    _, enter, confirm = events  # первым — сигнал zone_intrusion
    assert enter.timestamp_s == pytest.approx(1.0, abs=0.01)  # реальный момент входа
    assert confirm.detected_at_s - enter.timestamp_s == pytest.approx(3.0, abs=0.21)
    assert fsm.state(CAM, 1, 1) == ZoneState.INSIDE


def test_enter_and_exit(zone_settings):
    events, _ = run(ZoneEventDetector(zone_settings), [(1, False), (5, True), (3, False)])
    assert types(events) == [
        EventType.ZONE_ENTER,
        EventType.ZONE_DWELL_CONFIRMED,
        EventType.ZONE_EXIT,
    ]
    exit_ev = events[-1]
    assert exit_ev.timestamp_s == pytest.approx(6.0, abs=0.01)
    assert exit_ev.dwell_seconds == pytest.approx(5.0, abs=0.01)


@pytest.mark.parametrize("fps", [5.0, 25.0])
def test_threshold_measured_in_seconds_not_frames(zone_settings, fps):
    fsm = ZoneEventDetector(zone_settings)
    events, _ = run(fsm, [(10, True)], fps=fps)
    confirm = [e for e in events if e.event_type == EventType.ZONE_DWELL_CONFIRMED][0]
    assert confirm.detected_at_s == pytest.approx(3.0, abs=1.0 / fps + 1e-6)


@pytest.mark.parametrize("threshold", [1.0, 3.0, 5.0])
def test_thresholds_1_3_5(zone_settings, threshold):
    fsm = ZoneEventDetector(zone_settings)
    events, _ = run(fsm, [(10, True)], dwell=threshold)
    confirm = [e for e in events if e.event_type == EventType.ZONE_DWELL_CONFIRMED][0]
    assert confirm.detected_at_s == pytest.approx(threshold, abs=0.21)
    # 2,5 с в зоне: подтверждение только при пороге 1 с
    fsm2 = ZoneEventDetector(zone_settings)
    events2, _ = run(fsm2, [(2.5, True), (2, False)], dwell=threshold)
    assert bool(types(events2)) == (threshold < 2.5)


def test_flicker_does_not_duplicate_events(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    # внутри, затем кратковременные выпадения по 0,2 с (меньше grace=0,5 с)
    timeline = [(4, True)] + [(0.2, False), (1, True)] * 5
    events, _ = run(fsm, timeline)
    assert types(events) == [EventType.ZONE_ENTER, EventType.ZONE_DWELL_CONFIRMED]


def test_flicker_during_entering_keeps_dwell(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    events, _ = run(fsm, [(1.6, True), (0.2, False), (1.6, True)])
    assert EventType.ZONE_DWELL_CONFIRMED in types(events)


def test_multiple_tracks_independent(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    events = []
    t = 0.0
    for i in range(40):  # 8 с при 5 FPS
        observations = [obs(1, True), obs(2, i >= 20), obs(3, False)]
        events += fsm.update(CAM, t, observations).events
        t += 0.2
    by_track = {e.track_id for e in events if e.event_type == EventType.ZONE_DWELL_CONFIRMED}
    assert by_track == {1, 2}


def test_one_track_several_zones(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    events, t = [], 0.0
    for i in range(40):
        events += fsm.update(CAM, t, [obs(1, True, zone_id=1), obs(1, i >= 15, zone_id=2)]).events
        t += 0.2
    confirmed = [
        (e.zone_id, e.timestamp_s) for e in events if e.event_type == EventType.ZONE_DWELL_CONFIRMED
    ]
    assert [z for z, _ in confirmed] == [1, 2]
    assert fsm.track_states(CAM, 1) == {1: ZoneState.INSIDE, 2: ZoneState.INSIDE}


def test_track_lost_then_reassociated_no_duplicate(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    events, t = [], 0.0
    for _ in range(25):  # 5 с внутри — вход подтверждён
        events += fsm.update(CAM, t, [obs(1, True)]).events
        t += 0.2
    for _ in range(10):  # 2 с трек не виден (окклюзия)
        events += fsm.update(CAM, t, []).events
        t += 0.2
    for _ in range(25):  # появился с новым ID на том же месте
        upd = fsm.update(CAM, t, [obs(7, True, point=(510.0, 505.0))])
        events += upd.events
        if upd.reassociations:
            assert upd.reassociations[0].old_track_id == 1
            assert upd.reassociations[0].new_track_id == 7
        t += 0.2
    assert types(events) == [EventType.ZONE_ENTER, EventType.ZONE_DWELL_CONFIRMED]
    assert fsm.state(CAM, 7, 1) == ZoneState.INSIDE


def test_track_lost_for_good_emits_single_exit(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    events, t = [], 0.0
    for _ in range(25):
        events += fsm.update(CAM, t, [obs(1, True)]).events
        t += 0.2
    for _ in range(60):  # 12 с без наблюдений > lost_timeout + reassociation_window
        events += fsm.update(CAM, t, []).events
        t += 0.2
    exits = [e for e in events if e.event_type == EventType.ZONE_EXIT]
    assert len(exits) == 1 and exits[0].reason == "track_lost"


def test_new_far_track_is_not_reassociated(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    t = 0.0
    for _ in range(25):
        fsm.update(CAM, t, [obs(1, True)])
        t += 0.2
    for _ in range(10):
        fsm.update(CAM, t, [])
        t += 0.2
    upd = fsm.update(CAM, t, [obs(9, True, point=(100.0, 100.0))], frame_diag=1414.0)
    assert upd.reassociations == []
    assert fsm.state(CAM, 9, 1) == ZoneState.ENTERING


def test_signal_gap_pauses_clock(zone_settings):
    """Потеря видеосигнала на 30 с: нет ложного выхода и повторного входа."""
    fsm = ZoneEventDetector(zone_settings)
    events, t = [], 0.0
    for _ in range(25):
        events += fsm.update(CAM, t, [obs(1, True)]).events
        t += 0.2
    t += 30.0  # кадров нет 30 секунд
    fsm.notify_gap(CAM, 30.0)
    for _ in range(25):
        events += fsm.update(CAM, t, [obs(1, True)]).events
        t += 0.2
    assert types(events) == [EventType.ZONE_ENTER, EventType.ZONE_DWELL_CONFIRMED]


def test_zero_threshold_immediate(zone_settings):
    fsm = ZoneEventDetector(zone_settings)
    upd = fsm.update(CAM, 0.0, [obs(1, True, dwell=0.0)])
    assert types(upd.events) == [EventType.ZONE_ENTER, EventType.ZONE_DWELL_CONFIRMED]


# ---------------------------------------------------------------- частичное перекрытие
def test_occluded_observation_holds_state(zone_settings):
    """Пока ноги закрыты другим человеком (inside=None), выхода нет."""
    fsm = ZoneEventDetector(zone_settings)
    events, t = [], 0.0
    for _ in range(25):
        events += fsm.update(CAM, t, [obs(1, True)]).events
        t += 0.2
    for _ in range(30):  # 6 с перекрытия: рамка обрезана, нижняя точка «вне зоны» недостоверна
        events += fsm.update(CAM, t, [obs(1, None)]).events
        t += 0.2
    assert types(events) == [EventType.ZONE_ENTER, EventType.ZONE_DWELL_CONFIRMED]
    assert fsm.state(CAM, 1, 1) == ZoneState.INSIDE


def test_occluded_track_reassociated_by_bbox_overlap(zone_settings):
    """Трек потерян за перекрывающим человеком, появился новый ID с рамкой «только голова»."""
    fsm = ZoneEventDetector(zone_settings)
    body = (450.0, 250.0, 550.0, 540.0)
    occluder = (380.0, 320.0, 640.0, 690.0)
    head = (470.0, 250.0, 530.0, 322.0)
    events, t = [], 0.0
    for _ in range(25):
        o = ZoneObservation(1, 1, True, (500.0, 540.0), 3.0, "Зона", body)
        events += fsm.update(CAM, t, [o]).events
        t += 0.2
    reassoc = []
    for _ in range(50):  # 10 с: старый трек пропал, перекрывающий человек стоит на месте
        obs_list = [
            ZoneObservation(2, 1, False, (510.0, 690.0), 3.0, "Зона", occluder),
            ZoneObservation(5, 1, None, (500.0, 322.0), 3.0, "Зона", head),
        ]
        upd = fsm.update(CAM, t, obs_list)
        events += upd.events
        reassoc += upd.reassociations
        t += 0.2
    assert [(r.old_track_id, r.new_track_id) for r in reassoc] == [(1, 5)]
    assert EventType.ZONE_EXIT not in types(events)
    assert fsm.state(CAM, 5, 1) == ZoneState.INSIDE
