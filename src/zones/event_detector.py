"""Конечный автомат событий зоны для каждой пары (camera_id, track_id, zone_id).

OUTSIDE → ENTERING → (dwell ≥ порога) → INSIDE → EXITING → (grace истёк) → OUTSIDE

* Переход OUTSIDE → ENTERING сразу даёт ``zone_intrusion`` (сигнал о входе без ожидания
  порога; настройка ``immediate_entry_event``). Порог нужен для ``zone_enter`` и
  ``zone_dwell_confirmed`` — подтверждённого входа, по которому считаются нарушения.
* Время — только по временным меткам видео (секунды), а не по числу кадров.
* Кратковременные «выпадения» из зоны (ошибки детекции) поглощаются grace-периодом.
* Потерянный трек, находившийся в зоне, не порождает немедленный zone_exit: в течение
  ``reassociation_window_seconds`` новый трек рядом с последней позицией наследует
  состояние (без повторного zone_enter). Время разрыва видеосигнала в окно не входит.
* Частичное перекрытие: если нижнюю кромку рамки закрывает человек ближе к камере,
  наблюдение неопределённо (``inside=None``) и состояние удерживается. Потерянный трек,
  чью последнюю рамку перекрывает другой человек, ждёт дольше (до ``occlusion_max_hold_seconds``),
  а переассоциация допускается и по перекрытию рамок (видна только голова).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum

from src.core.settings import ZoneSettings
from src.core.types import EventType, ZoneEvent

logger = logging.getLogger(__name__)


class ZoneState(str, Enum):
    OUTSIDE = "OUTSIDE"
    ENTERING = "ENTERING"
    INSIDE = "INSIDE"
    EXITING = "EXITING"


BBox = tuple[float, float, float, float]


@dataclass
class ZoneObservation:
    track_id: int
    zone_id: int
    inside: bool | None  # None — положение ног не наблюдаемо (перекрытие)
    point: tuple[float, float]
    dwell_threshold_s: float
    zone_name: str = ""
    bbox: BBox | None = None


@dataclass
class _Record:
    state: ZoneState = ZoneState.OUTSIDE
    enter_start: float | None = None
    outside_since: float | None = None  # для ENTERING: начало кратковременного выпадения
    exit_start: float | None = None
    confirmed_at: float | None = None
    last_seen: float = 0.0
    last_point: tuple[float, float] = (0.0, 0.0)
    last_bbox: BBox | None = None
    dwell_threshold_s: float = 3.0
    zone_name: str = ""
    inherited_from: int | None = None


@dataclass
class _LostRecord:
    track_id: int
    record: _Record
    lost_at: float  # отсчёт окна переассоциации (сдвигается, пока трек перекрыт)
    first_lost: float = 0.0


def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection(a: BBox, b: BBox) -> float:
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def boxes_overlap(new: BBox, old: BBox, min_cover: float = 0.5) -> bool:
    """Новая рамка в основном лежит внутри старой (частично видимый человек) или IoU ≥ 0.3."""
    inter = _intersection(new, old)
    if inter <= 0:
        return False
    union = _area(new) + _area(old) - inter
    return inter / max(1e-6, _area(new)) >= min_cover or inter / max(1e-6, union) >= 0.3


@dataclass
class Reassociation:
    camera_id: int
    zone_id: int
    old_track_id: int
    new_track_id: int
    timestamp_s: float


Key = tuple[int, int, int]  # camera_id, track_id, zone_id


@dataclass
class FsmUpdate:
    events: list[ZoneEvent] = field(default_factory=list)
    reassociations: list[Reassociation] = field(default_factory=list)


class ZoneEventDetector:
    def __init__(self, settings: ZoneSettings | None = None):
        self.settings = settings or ZoneSettings()
        self._states: dict[Key, _Record] = {}
        self._lost: dict[tuple[int, int], list[_LostRecord]] = {}

    # ------------------------------------------------------------------
    def state(self, camera_id: int, track_id: int, zone_id: int) -> ZoneState:
        rec = self._states.get((camera_id, track_id, zone_id))
        return rec.state if rec else ZoneState.OUTSIDE

    def dwell_seconds(self, camera_id: int, track_id: int, zone_id: int, now: float) -> float:
        rec = self._states.get((camera_id, track_id, zone_id))
        if rec is None or rec.enter_start is None or rec.state == ZoneState.OUTSIDE:
            return 0.0
        return max(0.0, now - rec.enter_start)

    def track_states(self, camera_id: int, track_id: int) -> dict[int, ZoneState]:
        return {
            k[2]: r.state for k, r in self._states.items() if k[0] == camera_id and k[1] == track_id
        }

    def notify_gap(self, camera_id: int, gap_seconds: float) -> None:
        """Разрыв сигнала: «ставим часы на паузу», чтобы не создавать ложных событий."""
        if gap_seconds <= 0:
            return
        for (cam, _, _), rec in self._states.items():
            if cam != camera_id:
                continue
            rec.last_seen += gap_seconds
            for attr in ("enter_start", "exit_start", "outside_since"):
                value = getattr(rec, attr)
                if value is not None:
                    setattr(rec, attr, value + gap_seconds)
        for (cam, _), lost in self._lost.items():
            if cam == camera_id:
                for item in lost:
                    item.lost_at += gap_seconds
                    item.first_lost += gap_seconds
        logger.info(
            "Учтён разрыв видеосигнала",
            extra={"camera_id": camera_id, "gap_s": round(gap_seconds, 2)},
        )

    def reset(self) -> None:
        self._states.clear()
        self._lost.clear()

    # ------------------------------------------------------------------
    def update(
        self,
        camera_id: int,
        timestamp: float,
        observations: list[ZoneObservation],
        frame_diag: float = 2203.0,
    ) -> FsmUpdate:
        out = FsmUpdate()
        seen: set[Key] = set()
        for obs in observations:
            key = (camera_id, obs.track_id, obs.zone_id)
            seen.add(key)
            rec = self._states.get(key)
            if rec is None:
                rec = _Record(dwell_threshold_s=obs.dwell_threshold_s, zone_name=obs.zone_name)
                self._states[key] = rec
            rec.dwell_threshold_s = obs.dwell_threshold_s
            rec.zone_name = obs.zone_name or rec.zone_name
            rec.last_seen = timestamp
            if obs.inside is not None:  # при перекрытии храним последнюю надёжную позицию
                rec.last_point = obs.point
                rec.last_bbox = obs.bbox
            self._step(camera_id, obs, rec, timestamp, frame_diag, out)
        self._handle_unobserved(camera_id, timestamp, seen)
        current = [o.bbox for o in observations if o.bbox is not None]
        self._expire_lost(camera_id, timestamp, out, current)
        return out

    def _step(
        self, cam: int, obs: ZoneObservation, rec: _Record, t: float, diag: float, out: FsmUpdate
    ) -> None:
        grace = self.settings.exit_grace_period_seconds
        if rec.state == ZoneState.OUTSIDE:
            if obs.inside is False:
                return
            if self._try_reassociate(cam, obs, rec, t, diag, out):
                return
            if obs.inside is None:
                return
            rec.state = ZoneState.ENTERING
            rec.enter_start = t
            rec.outside_since = None
            if self.settings.immediate_entry_event:  # сигнал сразу, порог — для подтверждения
                out.events.append(
                    self._event(EventType.ZONE_INTRUSION, cam, obs.track_id, obs.zone_id, rec, t, t)
                )
        elif obs.inside is None:
            return  # положение ног не наблюдаемо — удерживаем состояние и таймеры
        if rec.state == ZoneState.ENTERING:
            if obs.inside:
                rec.outside_since = None
                assert rec.enter_start is not None
                if t - rec.enter_start >= rec.dwell_threshold_s - 1e-9:
                    rec.state = ZoneState.INSIDE
                    rec.confirmed_at = t
                    out.events.append(
                        self._event(
                            EventType.ZONE_ENTER,
                            cam,
                            obs.track_id,
                            obs.zone_id,
                            rec,
                            rec.enter_start,
                            t,
                        )
                    )
                    out.events.append(
                        self._event(
                            EventType.ZONE_DWELL_CONFIRMED,
                            cam,
                            obs.track_id,
                            obs.zone_id,
                            rec,
                            t,
                            t,
                        )
                    )
            else:
                if rec.outside_since is None:
                    rec.outside_since = t
                if t - rec.outside_since >= grace:
                    self._to_outside(rec)
            return
        if rec.state == ZoneState.INSIDE:
            if obs.inside:
                return
            rec.state = ZoneState.EXITING
            rec.exit_start = t
        if rec.state == ZoneState.EXITING:
            if obs.inside:
                rec.state = ZoneState.INSIDE
                rec.exit_start = None
                return
            assert rec.exit_start is not None
            if t - rec.exit_start >= grace - 1e-9:
                out.events.append(
                    self._event(
                        EventType.ZONE_EXIT, cam, obs.track_id, obs.zone_id, rec, rec.exit_start, t
                    )
                )
                self._to_outside(rec)

    @staticmethod
    def _to_outside(rec: _Record) -> None:
        rec.state = ZoneState.OUTSIDE
        rec.enter_start = rec.exit_start = rec.outside_since = rec.confirmed_at = None
        rec.inherited_from = None

    def _try_reassociate(
        self, cam: int, obs: ZoneObservation, rec: _Record, t: float, diag: float, out: FsmUpdate
    ) -> bool:
        candidates = self._lost.get((cam, obs.zone_id), [])
        if not candidates:
            return False
        max_dist = self.settings.reassociation_distance_ratio * diag
        best, best_d = None, math.inf
        for item in candidates:
            near = obs.inside is True and math.dist(item.record.last_point, obs.point) <= max_dist
            overlap = (
                obs.bbox is not None
                and item.record.last_bbox is not None
                and boxes_overlap(obs.bbox, item.record.last_bbox)
            )
            if not (near or overlap):
                continue
            d = math.dist(item.record.last_point, obs.point)
            if d < best_d:
                best, best_d = item, d
        if best is None:
            return False
        candidates.remove(best)
        old = best.record
        rec.state = ZoneState.INSIDE
        rec.enter_start = old.enter_start
        rec.confirmed_at = old.confirmed_at
        rec.exit_start = None
        rec.inherited_from = best.track_id
        out.reassociations.append(Reassociation(cam, obs.zone_id, best.track_id, obs.track_id, t))
        logger.info(
            "Трек переассоциирован без нового события входа",
            extra={
                "camera_id": cam,
                "zone_id": obs.zone_id,
                "old_track": best.track_id,
                "new_track": obs.track_id,
            },
        )
        return True

    def _handle_unobserved(self, cam: int, t: float, seen: set[Key]) -> None:
        timeout = self.settings.lost_track_timeout_seconds
        for key in [k for k in self._states if k[0] == cam and k not in seen]:
            rec = self._states[key]
            if t - rec.last_seen <= timeout:
                continue
            del self._states[key]
            if rec.state in (ZoneState.INSIDE, ZoneState.EXITING):
                self._lost.setdefault((cam, key[2]), []).append(
                    _LostRecord(key[1], rec, rec.last_seen, rec.last_seen)
                )

    def _expire_lost(self, cam: int, t: float, out: FsmUpdate, current: list[BBox]) -> None:
        window = self.settings.reassociation_window_seconds
        max_hold = self.settings.occlusion_max_hold_seconds
        for (c, zone_id), items in self._lost.items():
            if c != cam:
                continue
            for item in list(items):
                last = item.record.last_bbox
                occluded = (
                    last is not None
                    and t - item.first_lost <= max_hold
                    and any(_intersection(b, last) >= 0.3 * _area(last) for b in current)
                )
                if occluded:  # место человека закрыто другим — окно отсчитывается после перекрытия
                    item.lost_at = t
                    continue
                if t - item.lost_at > window:
                    items.remove(item)
                    ts = (
                        item.record.exit_start
                        if item.record.exit_start is not None
                        else item.lost_at
                    )
                    ev = self._event(
                        EventType.ZONE_EXIT, cam, item.track_id, zone_id, item.record, ts, t
                    )
                    ev.reason = "track_lost"
                    out.events.append(ev)

    @staticmethod
    def _event(
        kind: EventType, cam: int, track_id: int, zone_id: int, rec: _Record, ts: float, now: float
    ) -> ZoneEvent:
        dwell = (ts if kind == EventType.ZONE_EXIT else now) - (rec.enter_start or ts)
        return ZoneEvent(
            event_type=kind,
            camera_id=cam,
            zone_id=zone_id,
            track_id=track_id,
            timestamp_s=ts,
            detected_at_s=now,
            zone_name=rec.zone_name,
            dwell_seconds=max(0.0, dwell),
        )
