"""Журнал событий: SQLite + JSONL, кадры событий, JSON-записи решений моделей."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.core.types import ZoneEvent
from src.storage.database import Database
from src.storage.models import EventRecord

logger = logging.getLogger(__name__)


@dataclass
class RunContext:
    run_id: str
    zone_method: str
    tracker: str
    recognition_model: str
    strategy: str
    time_type: str = "video_position"
    to_wall: Callable[[float], datetime | None] = lambda _t: None


def dedup_key(run_id: str, ev: ZoneEvent) -> str:
    return f"{run_id}:{ev.camera_id}:{ev.zone_id}:{ev.track_id}:{ev.event_type.value}:{ev.timestamp_s:.1f}"


class EventLogger:
    def __init__(
        self,
        db: Database | None,
        events_jsonl: Path | None,
        decisions_jsonl: Path | None,
        frames_dir: Path | None,
    ):
        self.db = db
        self.events_jsonl = events_jsonl
        self.decisions_jsonl = decisions_jsonl
        self.frames_dir = frames_dir
        self._seen: set[str] = set()
        self._lock = threading.Lock()
        for p in (events_jsonl, decisions_jsonl):
            if p is not None:
                p.parent.mkdir(parents=True, exist_ok=True)
        if frames_dir is not None:
            frames_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def build_record(
        self, ev: ZoneEvent, ctx: RunContext, frame_path: str | None = None
    ) -> dict[str, Any]:
        wall = ctx.to_wall(ev.timestamp_s)
        rec = ev.recognition
        return {
            "event_id": str(uuid.uuid4()),
            "timestamp": wall.isoformat().replace("+00:00", "Z") if wall else None,
            "time_type": ctx.time_type,
            "video_position_s": round(ev.timestamp_s, 3),
            "camera_id": ev.camera_id,
            "zone_id": ev.zone_id,
            "zone_name": ev.zone_name,
            "track_id": ev.track_id,
            "employee_id": rec.employee_id if rec else None,
            "employee_name": rec.employee_name if rec else None,
            "event_type": ev.event_type.value,
            "access_status": ev.access_status.value if ev.access_status else None,
            "recognition_confidence": (
                round(rec.confidence, 4) if rec and rec.confidence is not None else None
            ),
            "zone_method": ctx.zone_method,
            "tracker": ctx.tracker,
            "recognition_model": ctx.recognition_model,
            "strategy": ctx.strategy,
            "frame_path": frame_path,
            "run_id": ctx.run_id,
            "details": {
                "detected_at_s": round(ev.detected_at_s, 3),
                "dwell_seconds": round(ev.dwell_seconds, 2),
                "reason": ev.reason,
                "recognition_status": rec.status.value if rec else None,
                "recognition_reason": rec.reason if rec else None,
                **ev.extra,
            },
        }

    def is_duplicate(self, ev: ZoneEvent, ctx: RunContext) -> bool:
        return dedup_key(ctx.run_id, ev) in self._seen

    def save_frame(self, image: np.ndarray, name: str) -> str | None:
        if self.frames_dir is None:
            return None
        path = self.frames_dir / f"{name}.jpg"
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85]):
            logger.error("Не удалось сохранить кадр события", extra={"path": str(path)})
            return None
        return path.as_posix()

    def log_event(
        self, ev: ZoneEvent, ctx: RunContext, frame: np.ndarray | None = None
    ) -> dict[str, Any] | None:
        """Сохраняет событие. Возвращает запись или None, если это дубликат."""
        key = dedup_key(ctx.run_id, ev)
        with self._lock:
            if key in self._seen:
                return None
            self._seen.add(key)
        record = self.build_record(ev, ctx)
        if frame is not None:
            record["frame_path"] = self.save_frame(
                frame, f"{ctx.run_id[:8]}_{record['event_id'][:8]}_{ev.event_type.value}"
            )
        if self.db is not None:
            try:
                with self.db.session() as s:
                    s.add(EventRecord(dedup_key=key, **{k: v for k, v in record.items()}))
                    s.commit()
            except IntegrityError:
                logger.info("Дубликат события отклонён БД", extra={"dedup_key": key})
                return None
        if self.events_jsonl is not None:
            with self._lock, self.events_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info(
            "Событие",
            extra={k: record[k] for k in ("event_type", "zone_id", "track_id", "access_status")},
        )
        return record

    def log_decision(self, payload: dict[str, Any]) -> None:
        """Структурированная запись о каждом решении модели (без embedding)."""
        if self.decisions_jsonl is None:
            return
        payload = {
            k: v for k, v in payload.items() if k not in ("embedding", "embeddings", "feature")
        }
        with self._lock, self.decisions_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def query_events(db: Database, **filters: Any) -> list[dict[str, Any]]:
    """События журнала, новые — первыми. Фильтры: camera_id, zone_id, event_type,
    access_status, run_id, employee_id — равенство; event_types — список типов; start, end —
    время записи в UTC (start включительно, end — нет, см. day_bounds/period_bounds); limit."""
    with db.session() as s:
        q = select(EventRecord).order_by(
            EventRecord.created_at.desc(), EventRecord.video_position_s.desc()
        )
        if filters.get("start") is not None:
            q = q.where(EventRecord.created_at >= filters["start"])
        if filters.get("end") is not None:
            q = q.where(EventRecord.created_at < filters["end"])
        if filters.get("event_types"):
            q = q.where(EventRecord.event_type.in_(list(filters["event_types"])))
        for field_name in (
            "camera_id",
            "zone_id",
            "event_type",
            "access_status",
            "run_id",
            "employee_id",
        ):
            value = filters.get(field_name)
            if value is not None:
                q = q.where(getattr(EventRecord, field_name) == value)
        if filters.get("limit"):
            q = q.limit(int(filters["limit"]))
        rows = list(s.scalars(q))
    cols = [c.name for c in EventRecord.__table__.columns]
    return [{c: getattr(r, c) for c in cols} for r in rows]


VIOLATION_STATUSES = ("denied", "unknown", "uncertain")


def day_bounds(day: date | None = None) -> tuple[datetime, datetime]:
    """Начало и конец местных суток (по часам компьютера) — в UTC, как хранится created_at."""
    day = day or datetime.now().date()
    start = datetime.combine(day, dtime.min).astimezone()  # местная полночь
    return start.astimezone(timezone.utc), (start + timedelta(days=1)).astimezone(timezone.utc)


def period_bounds(first: date, last: date) -> tuple[datetime, datetime]:
    """С начала местных суток first до конца местных суток last (порядок дат не важен) — в UTC."""
    a, b = sorted((first, last))
    return day_bounds(a)[0], day_bounds(b)[1]


ALLOWED = "allowed"
_ACCESS_KINDS = ("zone_dwell_confirmed", "zone_enter", "access_status_changed")
ENTRY_KINDS = ("zone_intrusion", "zone_enter")


def entry_rows(rows: Iterable[Mapping[str, Any]]) -> list[Any]:
    """Записи журнала, которые означают вход человека в опасную зону, — в исходном порядке.

    Вход — сигнал ``zone_intrusion``; в запусках прежних версий, где его нет, — ``zone_enter``.
    Так каждый вход считается один раз (правило summarize_entries)."""
    rows = list(rows)
    with_signal = {r.get("run_id") for r in rows if r.get("event_type") == "zone_intrusion"}
    return [
        r
        for r in rows
        if r.get("event_type") in ENTRY_KINDS
        and (r.get("event_type") == "zone_intrusion") == (r.get("run_id") in with_signal)
    ]


def track_people(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[Any, Any], int]:
    """(запуск, трек) → сотрудник, которого система узнала на этом треке.

    Вход часто записывается раньше, чем человека узнали по лицу; более поздние события того же
    трека (подтверждение входа, уточнение статуса, выход) уже содержат сотрудника. Записи идут
    новыми вперёд (как отдаёт query_events), поэтому берётся последнее узнавание."""
    out: dict[tuple[Any, Any], int] = {}
    for r in rows:
        if r.get("employee_id") is not None:
            out.setdefault((r.get("run_id"), r.get("track_id")), int(r["employee_id"]))
    return out


def event_employee(row: Mapping[str, Any], people: Mapping[tuple[Any, Any], int]) -> int | None:
    """Сотрудник события: записанный в нём или узнанный на том же треке (см. track_people)."""
    if row.get("employee_id") is not None:
        return int(row["employee_id"])
    return people.get((row.get("run_id"), row.get("track_id")))


def filter_employees(
    rows: Iterable[Mapping[str, Any]],
    employee_ids: Iterable[int] | None,
    context: Iterable[Mapping[str, Any]] | None = None,
) -> list[Any]:
    """Оставляет события указанных сотрудников; None — без фильтра. context — все записи, по
    которым ищется узнавание на треке (по умолчанию сами rows)."""
    rows = list(rows)
    if employee_ids is None:
        return rows
    wanted = {int(i) for i in employee_ids}
    people = track_people(rows if context is None else context)
    return [r for r in rows if event_employee(r, people) in wanted]


def summarize_entries(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Входы в опасные зоны и нарушения по записям журнала (один источник правды для конвейера,
    страницы «Анализ видео», главной панели).

    * Вход — сигнал ``zone_intrusion`` (сразу, без порога); в запусках прежних версий, где его
      нет, — ``zone_enter``.
    * Нарушение — вход человека без подтверждённого допуска (нет допуска, неизвестный,
      неопределённо). Засчитывается сразу. Не считается нарушением, если за время пребывания
      система узнала этого человека (тот же запуск, трек и зона) и у него есть допуск
      («Допущен» в подтверждении входа или в уточнении статуса)."""
    rows = list(rows)
    entries = entry_rows(rows)
    allowed = {
        (r.get("run_id"), r.get("track_id"), r.get("zone_id"))
        for r in rows
        if r.get("event_type") in _ACCESS_KINDS and r.get("access_status") == ALLOWED
    }
    out: dict[str, Any] = {
        "entries": 0,
        "violations": 0,
        "last_entry_at": None,
        "violation_rows": [],
    }
    for r in entries:
        out["entries"] += 1
        key = (r.get("run_id"), r.get("track_id"), r.get("zone_id"))
        if r.get("access_status") in VIOLATION_STATUSES and key not in allowed:
            out["violations"] += 1
            out["violation_rows"].append(r)
        created = r.get("created_at")
        if created is not None and (out["last_entry_at"] is None or created > out["last_entry_at"]):
            out["last_entry_at"] = created
    return out


_SUMMARY_COLS = ("run_id", "track_id", "zone_id", "event_type", "access_status", "created_at")


def _summary_rows(
    db: Database, camera_id: int | None, start: datetime | None, end: datetime | None
) -> list[dict[str, Any]]:
    cols = [getattr(EventRecord, c) for c in _SUMMARY_COLS]
    q = select(*cols).where(EventRecord.event_type.in_(["zone_intrusion", *_ACCESS_KINDS]))
    if start is not None:
        q = q.where(EventRecord.created_at >= start)
    if end is not None:
        q = q.where(EventRecord.created_at < end)
    if camera_id is not None:
        q = q.where(EventRecord.camera_id == camera_id)
    with db.session() as s:
        return [dict(zip(_SUMMARY_COLS, row, strict=True)) for row in s.execute(q)]


def day_counts(
    db: Database, camera_id: int | None = None, day: date | None = None
) -> dict[str, Any]:
    """Сводка журнала за местные сутки: входов в опасные зоны и нарушений (см. summarize_entries)."""
    start, end = day_bounds(day)
    return summarize_entries(_summary_rows(db, camera_id, start, end))


def total_counts(db: Database, camera_id: int | None = None) -> dict[str, Any]:
    """То же за всё время журнала."""
    return summarize_entries(_summary_rows(db, camera_id, None, None))
