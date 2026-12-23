"""Справочники: камеры, виды допусков, допуски сотрудников; перенос зон из YAML в БД (0.5.0)."""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from pathlib import Path

import yaml
from sqlalchemy import select

from src.access.permits import PermitIndex
from src.storage.database import Database
from src.storage.models import (
    AppMeta,
    Camera,
    Department,
    Employee,
    EmployeePermit,
    EventRecord,
    Location,
    PermitType,
    ProcessingRun,
    ZoneRecord,
)
from src.zones.zone_manager import Zone, write_yaml_section

logger = logging.getLogger(__name__)

MIGRATION_KEY = "directories_v050"

# типовые виды допусков — добавляются по кнопке, не автоматически
TYPICAL_PERMIT_TYPES = [
    ("Электробезопасность, группа III", "Работы в электроустановках до 1000 В"),
    ("Электробезопасность, группа IV", "Работы в электроустановках до и выше 1000 В"),
    ("Электробезопасность, группа V", "Руководство работами в электроустановках"),
    ("Работы на высоте", "Удостоверение о допуске к работам на высоте"),
    ("Наряд-допуск", "Разовый допуск по наряду на конкретные работы"),
    ("Газоопасные работы", "Работы в загазованной среде, колодцах, ёмкостях"),
    ("Работа с грузоподъёмными механизмами", "Стропальщик, оператор крана"),
]


class DirectoryError(ValueError):
    """Ошибка изменения справочника (текст показывается пользователю)."""


KEEP = object()  # «не менять» для необязательных аргументов, где None — осмысленное значение


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def _location_text(s, location_id: int | None) -> str | None:
    """«Подразделение · Место» или None, если места нет в справочнике."""
    loc = s.get(Location, location_id) if location_id is not None else None
    if loc is None:
        return None
    dep = s.get(Department, loc.department_id)
    return f"{dep.name} · {loc.name}" if dep else loc.name


def _iso(d: date | str | None) -> str | None:
    if d is None or d == "":
        return None
    return d.isoformat() if isinstance(d, date) else date.fromisoformat(str(d)).isoformat()


# ---------------------------------------------------------------- камеры
class CameraRepository:
    def __init__(self, db: Database, yaml_path: Path | None = None):
        self.db = db
        self.yaml_path = yaml_path  # резервная копия (раздел cameras в config/zones.yaml)

    def list(self, active_only: bool = False) -> list[Camera]:
        with self.db.session() as s:
            q = select(Camera).order_by(Camera.id)
            if active_only:
                q = q.where(Camera.active == 1)
            return list(s.scalars(q))

    def get(self, camera_id: int) -> Camera | None:
        with self.db.session() as s:
            return s.get(Camera, camera_id)

    def names(self) -> dict[int, str]:
        return {c.id: c.name for c in self.list()}

    def label(self, camera_id: int | None) -> str:
        if camera_id is None:
            return "—"
        cam = self.get(int(camera_id))
        return f"{camera_id} · {cam.name}" if cam else f"Камера {camera_id}"

    def save(
        self,
        camera_id: int,
        name: str,
        location: str = "",
        source: str | None = None,
        active: bool = True,
        note: str = "",
        create: bool = False,
        follow_motion: bool | None = None,
        location_id=KEEP,
    ) -> Camera:
        """``follow_motion=None`` — не менять признак «камера движется».

        ``location_id`` — место из справочника «Подразделения» (None — без места; по умолчанию
        не менять). Если место задано, ``location`` заполняется его названием
        «Подразделение · Место», а переданный текст игнорируется."""
        if camera_id < 0:
            raise DirectoryError("Номер камеры не может быть отрицательным")
        if not name.strip():
            raise DirectoryError("Укажите название камеры")
        with self.db.session() as s:
            cam = s.get(Camera, camera_id)
            if create and cam is not None:
                raise DirectoryError(f"Камера №{camera_id} уже есть в справочнике")
            cam = cam or Camera(id=camera_id)
            if location_id is not KEEP:
                if location_id is not None and s.get(Location, int(location_id)) is None:
                    raise DirectoryError("Место установки не найдено в справочнике")
                cam.location_id = None if location_id is None else int(location_id)
            cam.name = name.strip()
            cam.location = _location_text(s, cam.location_id) or location.strip()
            cam.source = (source or "").strip() or None
            cam.active, cam.note = int(active), note.strip()
            if follow_motion is not None:
                cam.follow_motion = int(follow_motion)
            elif cam.follow_motion is None:
                cam.follow_motion = 0
            s.add(cam)
            s.commit()
        self._backup()
        return cam

    def follows_motion(self, camera_id: int | None) -> bool:
        cam = self.get(int(camera_id)) if camera_id is not None else None
        return bool(cam is not None and cam.follow_motion)

    def delete(self, camera_id: int, zones: list[Zone]) -> None:
        used = [z for z in zones if z.camera_id == camera_id]
        if used:
            raise DirectoryError(
                "На камере есть зоны: "
                + ", ".join(f"#{z.zone_id} «{z.name}»" for z in used)
                + ". Удалите или перенесите их в редакторе зон."
            )
        with self.db.session() as s:
            cam = s.get(Camera, camera_id)
            if cam is not None:
                s.delete(cam)
                s.commit()
        self._backup()

    def _backup(self) -> None:
        if self.yaml_path is None:
            return
        cams = [
            {
                "id": c.id,
                "name": c.name,
                "location": c.location,
                "active": bool(c.active),
                "note": c.note,
                "follow_motion": bool(c.follow_motion),
                "location_id": c.location_id,
            }  # адрес потока (может содержать пароль камеры) в резервную копию не пишется
            for c in self.list()
        ]
        try:
            write_yaml_section(self.yaml_path, "cameras", cams)
        except OSError as exc:
            logger.warning("Резервная копия камер не записана", extra={"error": str(exc)})


# ---------------------------------------------------------------- подразделения и места
class OrgRepository:
    """Справочник «Подразделения» и подчинённый ему справочник «Места установки» (0.6.0)."""

    def __init__(self, db: Database, yaml_path: Path | None = None, cameras=None):
        self.db = db
        self.yaml_path = yaml_path  # резервная копия (раздел departments в config/zones.yaml)
        self.cameras: CameraRepository | None = cameras

    # ----- подразделения
    def list_departments(self) -> list[Department]:
        with self.db.session() as s:
            return list(s.scalars(select(Department).order_by(Department.name)))

    def get_department(self, department_id: int) -> Department | None:
        with self.db.session() as s:
            return s.get(Department, department_id)

    def save_department(
        self, name: str, head: str = "", note: str = "", department_id: int | None = None
    ) -> Department:
        name = _clean(name)
        if not name:
            raise DirectoryError("Укажите название подразделения")
        with self.db.session() as s:
            same = s.scalar(select(Department).where(Department.name == name))
            if same is not None and same.id != department_id:
                raise DirectoryError(f"Подразделение «{name}» уже есть")
            d = s.get(Department, department_id) if department_id else Department()
            if d is None:
                raise DirectoryError("Подразделение не найдено")
            d.name, d.head, d.note = name, head.strip(), note.strip()
            s.add(d)
            s.commit()
        self._refresh_camera_texts()
        self._backup()
        return d

    def delete_department(self, department_id: int) -> None:
        with self.db.session() as s:
            places = list(
                s.scalars(select(Location.name).where(Location.department_id == department_id))
            )
            if places:
                raise DirectoryError(
                    "В подразделении есть места установки: "
                    + ", ".join(f"«{p}»" for p in places)
                    + ". Сначала удалите их."
                )
            people = list(
                s.scalars(select(Employee.name).where(Employee.department_id == department_id))
            )
            if people:
                raise DirectoryError(
                    "В подразделении числятся сотрудники: "
                    + ", ".join(f"«{p}»" for p in people)
                    + ". Сначала переведите их в другое подразделение (раздел «Сотрудники»)."
                )
            d = s.get(Department, department_id)
            if d is not None:
                s.delete(d)
                s.commit()
        self._backup()

    # ----- места установки
    def list_locations(self, department_id: int | None = None) -> list[Location]:
        with self.db.session() as s:
            q = select(Location).order_by(Location.name)
            if department_id is not None:
                q = q.where(Location.department_id == department_id)
            return list(s.scalars(q))

    def get_location(self, location_id: int) -> Location | None:
        with self.db.session() as s:
            return s.get(Location, location_id)

    def location_labels(self) -> dict[int, str]:
        """id места → «Подразделение · Место» (для списков выбора)."""
        deps = {d.id: d.name for d in self.list_departments()}
        return {
            loc.id: f"{deps.get(loc.department_id, '?')} · {loc.name}"
            for loc in sorted(
                self.list_locations(), key=lambda x: (deps.get(x.department_id, ""), x.name)
            )
        }

    def save_location(
        self, department_id: int, name: str, note: str = "", location_id: int | None = None
    ) -> Location:
        name = _clean(name)
        if not name:
            raise DirectoryError("Укажите название места установки")
        with self.db.session() as s:
            if s.get(Department, department_id) is None:
                raise DirectoryError("Подразделение не найдено")
            same = s.scalar(
                select(Location).where(
                    Location.department_id == department_id, Location.name == name
                )
            )
            if same is not None and same.id != location_id:
                raise DirectoryError(f"Место «{name}» в этом подразделении уже есть")
            loc = s.get(Location, location_id) if location_id else Location()
            if loc is None:
                raise DirectoryError("Место установки не найдено")
            loc.department_id, loc.name, loc.note = department_id, name, note.strip()
            s.add(loc)
            s.commit()
        self._refresh_camera_texts()
        self._backup()
        return loc

    def delete_location(self, location_id: int) -> None:
        with self.db.session() as s:
            used = list(s.scalars(select(Camera).where(Camera.location_id == location_id)))
            if used:
                raise DirectoryError(
                    "Здесь установлены камеры: "
                    + ", ".join(f"№{c.id} «{c.name}»" for c in used)
                    + ". Сначала выберите для них другое место."
                )
            loc = s.get(Location, location_id)
            if loc is not None:
                s.delete(loc)
                s.commit()
        self._backup()

    def cameras_at(self) -> dict[int, list[int]]:
        """id места → номера камер на нём."""
        with self.db.session() as s:
            out: dict[int, list[int]] = {}
            for c in s.scalars(select(Camera).where(Camera.location_id.is_not(None))):
                out.setdefault(c.location_id, []).append(c.id)
            return out

    def _refresh_camera_texts(self) -> None:
        """После переименования — обновить текст места у камер."""
        changed = False
        with self.db.session() as s:
            for c in s.scalars(select(Camera).where(Camera.location_id.is_not(None))):
                text_ = _location_text(s, c.location_id)
                if text_ and text_ != c.location:
                    c.location, changed = text_, True
            s.commit()
        if changed and self.cameras is not None:
            self.cameras._backup()

    def _backup(self) -> None:
        if self.yaml_path is None:
            return
        deps = [
            {
                "id": d.id,
                "name": d.name,
                "head": d.head,
                "note": d.note,
                "locations": [
                    {"id": loc.id, "name": loc.name, "note": loc.note}
                    for loc in self.list_locations(d.id)
                ],
            }
            for d in self.list_departments()
        ]
        try:
            write_yaml_section(self.yaml_path, "departments", deps)
        except OSError as exc:
            logger.warning("Резервная копия подразделений не записана", extra={"error": str(exc)})


# ---------------------------------------------------------------- допуски
class PermitRepository:
    def __init__(self, db: Database):
        self.db = db

    # ----- виды допусков
    def list_types(self) -> list[PermitType]:
        with self.db.session() as s:
            return list(s.scalars(select(PermitType).order_by(PermitType.name)))

    def type_names(self) -> dict[int, str]:
        return {t.id: t.name for t in self.list_types()}

    def save_type(self, name: str, description: str = "", type_id: int | None = None) -> PermitType:
        name = " ".join(name.split())
        if not name:
            raise DirectoryError("Укажите название вида допуска")
        with self.db.session() as s:
            same = s.scalar(select(PermitType).where(PermitType.name == name))
            if same is not None and same.id != type_id:
                raise DirectoryError(f"Вид допуска «{name}» уже есть")
            t = s.get(PermitType, type_id) if type_id else PermitType()
            if t is None:
                raise DirectoryError("Вид допуска не найден")
            t.name, t.description = name, description.strip()
            s.add(t)
            s.commit()
            return t

    def add_typical_types(self) -> int:
        existing = set(self.type_names().values())
        added = 0
        for name, descr in TYPICAL_PERMIT_TYPES:
            if name not in existing:
                self.save_type(name, descr)
                added += 1
        return added

    def delete_type(self, type_id: int) -> int:
        """Удаляет вид допуска вместе с выданными допусками этого вида; возвращает их число.
        Требования зон чистит вызывающий (ZoneManager.remove_permit_type)."""
        with self.db.session() as s:
            t = s.get(PermitType, type_id)
            if t is None:
                return 0
            n = len(
                list(
                    s.scalars(
                        select(EmployeePermit).where(EmployeePermit.permit_type_id == type_id)
                    )
                )
            )
            s.delete(t)
            s.commit()
            return n

    # ----- допуски сотрудников
    def list_permits(self, employee_id: int | None = None) -> list[dict]:
        with self.db.session() as s:
            q = (
                select(EmployeePermit, Employee.name, PermitType.name)
                .join(Employee, Employee.id == EmployeePermit.employee_id)
                .join(PermitType, PermitType.id == EmployeePermit.permit_type_id)
                .order_by(Employee.name, PermitType.name, EmployeePermit.valid_to)
            )
            if employee_id is not None:
                q = q.where(EmployeePermit.employee_id == employee_id)
            return [
                {
                    "id": p.id,
                    "employee_id": p.employee_id,
                    "employee_name": emp_name,
                    "permit_type_id": p.permit_type_id,
                    "permit_type": type_name,
                    "number": p.number,
                    "valid_from": p.valid_from,
                    "valid_to": p.valid_to,
                    "note": p.note,
                }
                for p, emp_name, type_name in s.execute(q)
            ]

    def save_permit(
        self,
        employee_id: int,
        permit_type_id: int,
        number: str = "",
        valid_from: date | str | None = None,
        valid_to: date | str | None = None,
        note: str = "",
        permit_id: int | None = None,
    ) -> EmployeePermit:
        vf, vt = _iso(valid_from), _iso(valid_to)
        if vf and vt and vt < vf:
            raise DirectoryError("Дата окончания раньше даты начала")
        with self.db.session() as s:
            if s.get(Employee, employee_id) is None:
                raise DirectoryError("Сотрудник не найден")
            if s.get(PermitType, permit_type_id) is None:
                raise DirectoryError("Вид допуска не найден")
            p = s.get(EmployeePermit, permit_id) if permit_id else EmployeePermit()
            if p is None:
                raise DirectoryError("Допуск не найден")
            p.employee_id, p.permit_type_id = employee_id, permit_type_id
            p.number, p.note = number.strip(), note.strip()
            p.valid_from, p.valid_to = vf, vt
            s.add(p)
            s.commit()
            return p

    def delete_permit(self, permit_id: int) -> bool:
        with self.db.session() as s:
            p = s.get(EmployeePermit, permit_id)
            if p is None:
                return False
            s.delete(p)
            s.commit()
            return True

    def index(self) -> PermitIndex:
        """Снимок для проверки допуска при обработке видео."""
        idx = PermitIndex(type_names=self.type_names())
        with self.db.session() as s:
            for p in s.scalars(select(EmployeePermit)):
                idx.periods.setdefault(p.employee_id, {}).setdefault(p.permit_type_id, []).append(
                    (p.valid_from, p.valid_to)
                )
        return idx


# ---------------------------------------------------------------- перенос (0.5.0)
def migrate_directories(db: Database, zones_yaml: Path | None, default_camera_id: int) -> bool:
    """Один раз: зоны (и камеры, если есть) из YAML → БД; камеры по номерам из зон, запусков
    и событий → справочник «Камеры». Повторно не выполняется (отметка в app_meta), поэтому
    удалённые пользователем зоны и камеры не «воскресают» при перезапуске."""
    with db.session() as s:
        if s.get(AppMeta, MIGRATION_KEY) is not None:
            return False
        raw: dict = {}
        if zones_yaml is not None and zones_yaml.exists():
            with zones_yaml.open(encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        imported = 0
        for item in raw.get("zones") or []:
            try:
                z = Zone.model_validate(item)
            except Exception as exc:  # noqa: BLE001
                logger.error("Зона из YAML пропущена", extra={"zone": item, "error": str(exc)})
                continue
            if s.get(ZoneRecord, z.zone_id) is None:
                d = z.model_dump()
                d["active"] = int(d["active"])
                d["polygon"] = [list(p) for p in d["polygon"]]
                s.add(ZoneRecord(**d, updated_at=datetime.now(timezone.utc)))
                imported += 1
        for d in raw.get("departments") or []:
            if not isinstance(d, dict) or "id" not in d or s.get(Department, int(d["id"])):
                continue
            s.add(
                Department(
                    id=int(d["id"]),
                    name=str(d.get("name") or f"Подразделение {d['id']}"),
                    head=str(d.get("head") or ""),
                    note=str(d.get("note") or ""),
                )
            )
            for loc in d.get("locations") or []:
                if (
                    isinstance(loc, dict)
                    and "id" in loc
                    and s.get(Location, int(loc["id"])) is None
                ):
                    s.add(
                        Location(
                            id=int(loc["id"]),
                            department_id=int(d["id"]),
                            name=str(loc.get("name") or f"Место {loc['id']}"),
                            note=str(loc.get("note") or ""),
                        )
                    )
        s.flush()
        for c in raw.get("cameras") or []:
            if isinstance(c, dict) and "id" in c and s.get(Camera, int(c["id"])) is None:
                loc_id = c.get("location_id")
                s.add(
                    Camera(
                        id=int(c["id"]),
                        name=str(c.get("name") or f"Камера {c['id']}"),
                        location=str(c.get("location") or ""),
                        active=int(bool(c.get("active", True))),
                        note=str(c.get("note") or ""),
                        follow_motion=int(bool(c.get("follow_motion", False))),
                        location_id=(
                            int(loc_id)
                            if loc_id is not None and s.get(Location, int(loc_id))
                            else None
                        ),
                    )
                )
        s.flush()
        cam_ids = {default_camera_id}
        cam_ids |= set(s.scalars(select(ZoneRecord.camera_id).distinct()))
        cam_ids |= set(s.scalars(select(ProcessingRun.camera_id).distinct()))
        cam_ids |= set(s.scalars(select(EventRecord.camera_id).distinct()))
        for cid in sorted(i for i in cam_ids if i is not None and i >= 0):
            if s.get(Camera, cid) is None:
                s.add(Camera(id=cid, name=f"Камера {cid}"))
        s.add(AppMeta(key=MIGRATION_KEY, value=datetime.now(timezone.utc).isoformat()))
        s.commit()
    logger.info("Справочники 0.5.0: зоны перенесены в БД", extra={"zones": imported})
    return True
