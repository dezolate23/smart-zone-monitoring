"""Хранение и редактирование опасных зон с горячей перезагрузкой.

Два режима хранения:
* БД (рабочий режим с версии 0.5.0, ``db=...``) — зоны в таблице ``zones``; YAML-файл ``path``
  ведётся как резервная копия (перенос без базы данных, ручной просмотр);
* YAML (``db=None``) — тесты, бенчмарки, разметка по манифесту.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from shapely.geometry import Polygon

if TYPE_CHECKING:
    from src.storage.database import Database

logger = logging.getLogger(__name__)


class ZoneValidationError(ValueError):
    pass


def validate_polygon(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(pts) < 3:
        raise ValueError("Полигон должен содержать не менее 3 вершин")
    for x, y in pts:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("Координаты вершин должны быть относительными (0..1)")
    poly = Polygon(pts)
    if not poly.is_valid:
        raise ValueError("Полигон некорректен (самопересечение или вырожденность)")
    if poly.area < 1e-4:
        raise ValueError("Площадь полигона слишком мала")
    return [(float(x), float(y)) for x, y in pts]


class ZoneKeyframe(BaseModel):
    """Ручная поправка контура: на секунде ``time_s`` видео зона имеет контур ``polygon``
    (как ключевой кадр в CVAT). Нужна, когда камера движется или наклоняется."""

    time_s: float = Field(ge=0)
    polygon: list[tuple[float, float]]

    @field_validator("polygon")
    @classmethod
    def _check_polygon(cls, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return validate_polygon(pts)


class Zone(BaseModel):
    zone_id: int = Field(ge=1)
    name: str = Field(min_length=1, max_length=100)
    camera_id: int = Field(ge=0)
    polygon: list[tuple[float, float]]
    allowed_employee_ids: list[int] = Field(default_factory=list)
    # виды допусков (справочник «Допуски»), которые должны действовать у сотрудника все сразу
    required_permit_ids: list[int] = Field(default_factory=list)
    hazard: str = Field("", max_length=150)
    responsible: str = Field("", max_length=200)
    dwell_threshold_seconds: float | None = Field(3.0, ge=0, le=600)
    active: bool = True
    # секунда видео, на кадре которой нарисован основной контур ``polygon`` (опорный кадр)
    reference_time_s: float = Field(0.0, ge=0)
    # ручные поправки контура на других секундах (по возрастанию времени)
    keyframes: list[ZoneKeyframe] = Field(default_factory=list)
    # эталонное видео: на нём размечены основной контур и поправки (путь относительно
    # data/videos). На других видео этой камеры положение зоны находится по изображению —
    # сопоставлением кадра с кадрами эталона.
    reference_video: str | None = Field(None, max_length=500)

    @field_validator("polygon")
    @classmethod
    def _check_polygon(cls, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return validate_polygon(pts)

    @model_validator(mode="after")
    def _unique_ids(self) -> Zone:
        self.allowed_employee_ids = sorted(set(self.allowed_employee_ids))
        self.required_permit_ids = sorted(set(self.required_permit_ids))
        # одна поправка на секунду; совпадающая с опорным кадром заменяет основной контур
        by_time: dict[float, ZoneKeyframe] = {}
        for kf in self.keyframes:
            t = round(kf.time_s, 3)
            if t == round(self.reference_time_s, 3):
                self.polygon = kf.polygon
                continue
            by_time[t] = ZoneKeyframe(time_s=t, polygon=kf.polygon)
        self.keyframes = [by_time[t] for t in sorted(by_time)]
        return self

    def pixel_polygon(self, width: int, height: int) -> Polygon:
        return _pixel_polygon(tuple(self.polygon), width, height)

    @property
    def has_keyframes(self) -> bool:
        return bool(self.keyframes)

    def anchors(self) -> list[tuple[float, list[tuple[float, float]]]]:
        """Все известные контуры по времени: основной (опорный кадр) и ручные поправки."""
        items = [(self.reference_time_s, self.polygon)]
        items += [(kf.time_s, kf.polygon) for kf in self.keyframes]
        return sorted(items, key=lambda a: a[0])

    def polygon_at(self, t: float) -> list[tuple[float, float]]:
        """Контур на секунде ``t`` без учёта движения камеры: между поправками вершины
        переносятся линейно (если число вершин совпадает), до первой и после последней —
        ближайший контур."""
        anchors = self.anchors()
        if len(anchors) == 1 or t <= anchors[0][0]:
            return anchors[0][1]
        for (t0, p0), (t1, p1) in zip(anchors, anchors[1:], strict=False):
            if t0 <= t <= t1:
                if len(p0) != len(p1) or t1 == t0:
                    return p0 if t - t0 < t1 - t else p1
                a = (t - t0) / (t1 - t0)
                return [
                    (x0 + a * (x1 - x0), y0 + a * (y1 - y0))
                    for (x0, y0), (x1, y1) in zip(p0, p1, strict=True)
                ]
        return anchors[-1][1]

    def nearest_anchor(self, t: float) -> tuple[float, list[tuple[float, float]]]:
        return min(self.anchors(), key=lambda a: abs(a[0] - t))

    def keyframe_at(self, t: float) -> ZoneKeyframe | None:
        return next((kf for kf in self.keyframes if round(kf.time_s, 3) == round(t, 3)), None)

    def with_contour(
        self,
        polygon: list[tuple[float, float]],
        second: float | None,
        video: str | None,
        as_keyframe: bool,
    ) -> Zone:
        """Зона с контуром, нарисованным на кадре ``second`` видео ``video``.

        * кадр не из видео (изображение, поток) — заменяется основной контур;
        * то же видео, что эталон (или эталона ещё нет): поправка на эту секунду
          (``as_keyframe``) или новый основной контур, а секунда становится опорной;
        * другое видео: это видео становится эталоном, контур — основным, поправки прежнего
          эталона удаляются (их секунды относятся к другому ролику).
        """
        if second is None:
            return self.model_copy(update={"polygon": polygon})
        if self.reference_video and video and video != self.reference_video:
            return self.model_copy(
                update={
                    "polygon": polygon,
                    "reference_time_s": second,
                    "keyframes": [],
                    "reference_video": video,
                }
            )
        ref = self.reference_video or video
        if as_keyframe and round(second, 3) != round(self.reference_time_s, 3):
            kfs = [kf for kf in self.keyframes if round(kf.time_s, 3) != round(second, 3)]
            kfs.append(ZoneKeyframe(time_s=second, polygon=polygon))
            return Zone.model_validate(
                {**self.model_dump(), "keyframes": kfs, "reference_video": ref}
            )
        return Zone.model_validate(
            {
                **self.model_dump(),
                "polygon": polygon,
                "reference_time_s": second,
                "keyframes": [
                    kf for kf in self.keyframes if round(kf.time_s, 3) != round(second, 3)
                ],
                "reference_video": ref,
            }
        )

    def without_keyframe(self, t: float) -> Zone:
        return self.model_copy(
            update={
                "keyframes": [kf for kf in self.keyframes if round(kf.time_s, 3) != round(t, 3)]
            }
        )


@lru_cache(maxsize=256)
def _pixel_polygon(points: tuple[tuple[float, float], ...], width: int, height: int) -> Polygon:
    return Polygon([(x * width, y * height) for x, y in points])


def to_pixel_polygon(points: list[tuple[float, float]], width: int, height: int) -> Polygon:
    """Контур в долях кадра → пиксели (контур может частично выходить за кадр)."""
    return _pixel_polygon(tuple(points), width, height)


def write_yaml_section(path: Path, key: str, value: Any) -> None:
    """Атомарно заменяет один раздел YAML-файла (zones, cameras), остальные разделы сохраняются."""
    data: dict = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    data[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        # default_flow_style=None: вершины и списки ID — компактно, в одну строку
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False, default_flow_style=None)
    os.replace(tmp, path)


class ZoneManager:
    """CRUD над зонами. Изменения подхватываются без перезапуска приложения:
    в режиме БД — по отметке времени изменения таблицы, в режиме YAML — по mtime файла."""

    def __init__(
        self,
        path: str | os.PathLike[str] | None,
        max_zones_per_camera: int = 3,
        db: Database | None = None,
    ):
        self.path = Path(path) if path else None
        self.max_zones_per_camera = max_zones_per_camera
        self.db = db
        self.check_interval_s = 1.0  # режим БД: не чаще раза в секунду (вызывается на каждом кадре)
        self._zones: dict[int, Zone] = {}
        self._mtime: float | None = None
        self._stamp: tuple | None = None
        self._checked_at = 0.0
        self._lock = threading.RLock()
        if self.db is not None or (self.path is not None and self.path.exists()):
            self.reload()

    # ---------- загрузка/сохранение ----------
    def reload(self) -> None:
        if self.db is not None:
            self._reload_db()
            return
        with self._lock:
            if self.path is None or not self.path.exists():
                self._zones = {}
                return
            with self.path.open(encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
            self._zones = _validate_all(raw.get("zones", []))
            self._mtime = self.path.stat().st_mtime
            logger.info("Зоны загружены", extra={"count": len(self._zones)})

    def _reload_db(self) -> None:
        from sqlalchemy import select

        from src.storage.models import ZoneRecord

        with self._lock, self.db.session() as s:
            rows = list(s.scalars(select(ZoneRecord)))
            self._zones = _validate_all(_record_to_dict(r) for r in rows)
            self._stamp = self._db_stamp()
        self._checked_at = time.monotonic()

    def _db_stamp(self) -> tuple:
        from sqlalchemy import func, select

        from src.storage.models import ZoneRecord

        with self.db.session() as s:
            return tuple(s.execute(select(func.count(), func.max(ZoneRecord.updated_at))).one())

    def reload_if_changed(self) -> bool:
        if self.db is not None:
            now = time.monotonic()
            if now - self._checked_at < self.check_interval_s:
                return False
            self._checked_at = now
            if self._db_stamp() != self._stamp:
                self.reload()
                return True
            return False
        if self.path is None or not self.path.exists():
            return False
        mtime = self.path.stat().st_mtime
        if self._mtime is None or mtime != self._mtime:
            self.reload()
            return True
        return False

    def save(self) -> None:
        """YAML: основное хранилище (режим без БД) или резервная копия (режим БД)."""
        if self.path is None:
            return
        with self._lock:
            zones = [self._dump(z) for z in sorted(self._zones.values(), key=lambda z: z.zone_id)]
            write_yaml_section(self.path, "zones", zones)
            self._mtime = self.path.stat().st_mtime

    @staticmethod
    def _dump(zone: Zone) -> dict:
        d = zone.model_dump()
        d["polygon"] = [[round(x, 4), round(y, 4)] for x, y in zone.polygon]
        d["keyframes"] = [
            {"time_s": kf.time_s, "polygon": [[round(x, 4), round(y, 4)] for x, y in kf.polygon]}
            for kf in zone.keyframes
        ]
        return d

    def _db_write(self, zone: Zone | None, delete_id: int | None = None) -> None:
        from src.storage.models import ZoneRecord

        with self.db.session() as s:
            if delete_id is not None:
                row = s.get(ZoneRecord, delete_id)
                if row is not None:
                    s.delete(row)
            else:
                row = s.get(ZoneRecord, zone.zone_id) or ZoneRecord(zone_id=zone.zone_id)
                for k, v in self._dump(zone).items():
                    setattr(row, k, int(v) if k == "active" else v)
                row.updated_at = datetime.now(timezone.utc)
                s.add(row)
            s.commit()
        self._stamp = self._db_stamp()

    def _persist(self, zone: Zone | None = None, delete_id: int | None = None) -> None:
        if self.db is not None:
            self._db_write(zone, delete_id)
        self.save()

    # ---------- CRUD ----------
    def list_zones(self, camera_id: int | None = None, active_only: bool = False) -> list[Zone]:
        with self._lock:
            zones = sorted(self._zones.values(), key=lambda z: z.zone_id)
        if camera_id is not None:
            zones = [z for z in zones if z.camera_id == camera_id]
        if active_only:
            zones = [z for z in zones if z.active]
        return zones

    def get(self, zone_id: int) -> Zone | None:
        with self._lock:
            return self._zones.get(zone_id)

    def next_id(self) -> int:
        with self._lock:
            return max(self._zones, default=0) + 1

    def upsert(self, zone: Zone | dict, persist: bool = True) -> Zone:
        try:
            z = zone if isinstance(zone, Zone) else Zone.model_validate(zone)
        except Exception as exc:
            raise ZoneValidationError(str(exc)) from exc
        with self._lock:
            same_camera = [
                other
                for other in self._zones.values()
                if other.camera_id == z.camera_id and other.zone_id != z.zone_id
            ]
            if len(same_camera) >= self.max_zones_per_camera:
                raise ZoneValidationError(
                    f"Для камеры {z.camera_id} уже задано {len(same_camera)} зон "
                    f"(максимум {self.max_zones_per_camera}; параметр zones.max_zones_per_camera)"
                )
            self._zones[z.zone_id] = z
            if persist:
                self._persist(z)
        return z

    def delete(self, zone_id: int, persist: bool = True) -> bool:
        with self._lock:
            removed = self._zones.pop(zone_id, None) is not None
            if removed and persist:
                self._persist(delete_id=zone_id)
        return removed

    def set_allowed(self, zone_id: int, employee_ids: list[int]) -> Zone:
        zone = self.get(zone_id)
        if zone is None:
            raise KeyError(zone_id)
        return self.upsert(
            zone.model_copy(update={"allowed_employee_ids": sorted(set(employee_ids))})
        )

    def remove_employee(self, employee_id: int) -> None:
        """Удаление сотрудника из всех списков допуска."""
        self._remove_id("allowed_employee_ids", employee_id)

    def remove_permit_type(self, permit_type_id: int) -> None:
        """Удаление вида допуска из требований всех зон."""
        self._remove_id("required_permit_ids", permit_type_id)

    def _remove_id(self, field: str, value: int) -> None:
        with self._lock:
            for zone in list(self._zones.values()):
                ids = getattr(zone, field)
                if value in ids:
                    self.upsert(zone.model_copy(update={field: [i for i in ids if i != value]}))


def _validate_all(items) -> dict[int, Zone]:
    zones = {}
    for item in items:
        try:
            zone = Zone.model_validate(item)
        except Exception as exc:  # noqa: BLE001
            logger.error("Некорректная зона пропущена", extra={"zone": item, "error": str(exc)})
            continue
        zones[zone.zone_id] = zone
    return zones


def _record_to_dict(r) -> dict:
    return {
        "zone_id": r.zone_id,
        "name": r.name,
        "camera_id": r.camera_id,
        "polygon": r.polygon,
        "allowed_employee_ids": r.allowed_employee_ids or [],
        "required_permit_ids": r.required_permit_ids or [],
        "hazard": r.hazard or "",
        "responsible": r.responsible or "",
        "dwell_threshold_seconds": r.dwell_threshold_seconds,
        "active": bool(r.active),
        "reference_time_s": r.reference_time_s or 0.0,
        "keyframes": r.keyframes or [],
        "reference_video": getattr(r, "reference_video", None),
    }
