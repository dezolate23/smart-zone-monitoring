"""SQLite: подключение, репозиторий сотрудников и биометрических шаблонов."""

from __future__ import annotations

import logging
import os
import re
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine, event, inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.core.settings import Settings, database_url, resolve_path
from src.storage.models import Base, Department, Employee, FaceTemplate

logger = logging.getLogger(__name__)

CONSENT_SUFFIXES = (".pdf", ".jpg", ".jpeg", ".png")
CONSENT_MAX_BYTES = 20 * 2**20


class Database:
    def __init__(self, url: str):
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(url, connect_args=connect_args, future=True)
        if url.startswith("sqlite"):
            event.listen(self.engine, "connect", _sqlite_pragmas)
        Base.metadata.create_all(self.engine)
        _migrate(self.engine)
        self.session_factory = sessionmaker(self.engine, expire_on_commit=False, future=True)

    @classmethod
    def from_settings(cls, settings: Settings) -> Database:
        return cls(database_url(settings))

    def session(self) -> Session:
        return self.session_factory()


def _migrate(engine: Engine) -> None:
    """Добавляет в существующую БД столбцы, появившиеся в новых версиях (create_all их не добавляет).

    Только добавление nullable-столбцов: данные не меняются, операция идемпотентна.
    Столбец employees.badge_number (личный номер; распознавание по номеру удалено в 0.6.0)
    в старых базах остаётся, но программой не используется.
    """
    # 0.6.0: движущиеся камеры и ручные поправки контуров зон
    added = []
    for table, column, ddl in (
        ("cameras", "follow_motion", "INTEGER DEFAULT 0"),
        ("cameras", "location_id", "INTEGER"),
        ("employees", "department_id", "INTEGER"),
        ("zones", "reference_time_s", "FLOAT DEFAULT 0"),
        ("zones", "keyframes", "JSON"),
        ("zones", "reference_video", "VARCHAR(500)"),
        ("face_templates", "photo_id", "VARCHAR(32)"),
        ("face_templates", "source", "VARCHAR(200) DEFAULT ''"),
        ("face_templates", "thumb", "BLOB"),
    ):
        if column not in {c["name"] for c in inspect(engine).get_columns(table)}:
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
            added.append(f"{table}.{column}")
    if added:
        logger.info("БД обновлена: добавлены столбцы", extra={"columns": added})


def _department(s: Session, department_id: int | None) -> int | None:
    """Проверяет, что подразделение есть в справочнике; None — без подразделения."""
    if department_id is None:
        return None
    if s.get(Department, int(department_id)) is None:
        raise ValueError("Подразделение не найдено в справочнике")
    return int(department_id)


def _sqlite_pragmas(dbapi_conn, _record) -> None:  # noqa: ANN001
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA foreign_keys=ON")
    cur.execute("PRAGMA journal_mode=WAL")
    cur.close()


class TemplateCipher:
    """Опциональное шифрование шаблонов (Fernet). Ключ — из переменной окружения."""

    def __init__(self, env_name: str = "SZM_FERNET_KEY"):
        key = os.environ.get(env_name)
        self._fernet = None
        if key:
            try:
                from cryptography.fernet import Fernet

                self._fernet = Fernet(key.encode())
            except Exception as exc:  # noqa: BLE001
                logger.error("Некорректный ключ шифрования шаблонов", extra={"error": str(exc)})
        else:
            logger.warning(
                "Ключ шифрования не задан: шаблоны хранятся без шифрования", extra={"env": env_name}
            )

    @property
    def enabled(self) -> bool:
        return self._fernet is not None

    def encrypt(self, data: bytes) -> bytes:
        return self._fernet.encrypt(data) if self._fernet else data

    def decrypt(self, data: bytes, encrypted: bool) -> bytes:
        if not encrypted:
            return data
        if not self._fernet:
            raise RuntimeError("Шаблон зашифрован, но ключ шифрования не задан")
        return self._fernet.decrypt(data)


class EmployeeRepository:
    def __init__(self, db: Database, settings: Settings):
        self.db = db
        self.settings = settings
        self.cipher = TemplateCipher(settings.storage.encryption_key_env)
        faces_dir = resolve_path(settings.storage.faces_dir)
        assert faces_dir is not None
        self.faces_dir = faces_dir
        consents_dir = resolve_path(settings.storage.consents_dir)
        assert consents_dir is not None
        self.consents_dir = consents_dir

    def list(self) -> list[Employee]:
        with self.db.session() as s:
            return list(s.scalars(select(Employee).order_by(Employee.id)))

    def get(self, employee_id: int) -> Employee | None:
        with self.db.session() as s:
            return s.get(Employee, employee_id)

    def create(
        self,
        name: str,
        position: str = "",
        consent_reference: str | None = None,
        consent_date: str | None = None,
        department_id: int | None = None,
    ) -> Employee:
        if not name.strip():
            raise ValueError("Имя сотрудника не может быть пустым")
        with self.db.session() as s:
            emp = Employee(
                name=name.strip(),
                position=position.strip(),
                consent_reference=consent_reference,
                consent_date=consent_date,
                department_id=_department(s, department_id),
            )
            s.add(emp)
            s.commit()
            return emp

    def update(
        self,
        employee_id: int,
        name: str,
        position: str = "",
        consent_reference: str | None = None,
        consent_date: str | None = None,
        department_id: int | None = None,
    ) -> Employee:
        """Меняет основные данные сотрудника. Снять согласие можно только без шаблонов лица."""
        if not name.strip():
            raise ValueError("Имя сотрудника не может быть пустым")
        consent = (consent_reference or "").strip() or None
        if consent is None and self.template_counts().get(employee_id):
            raise ValueError(
                "У сотрудника есть шаблоны лица — сначала удалите их в карточке сотрудника "
                "(вкладка «Фото лица»), затем снимайте согласие"
            )
        with self.db.session() as s:
            emp = s.get(Employee, employee_id)
            if emp is None:
                raise KeyError(employee_id)
            emp.name = name.strip()
            emp.position = position.strip()
            emp.consent_reference = consent
            emp.consent_date = consent_date if consent else None
            emp.department_id = _department(s, department_id)
            s.commit()
            return emp

    def template_counts(self) -> dict[int, dict[str, int]]:
        out: dict[int, dict[str, int]] = {}
        with self.db.session() as s:
            for emp_id, model in s.execute(select(FaceTemplate.employee_id, FaceTemplate.model)):
                out.setdefault(emp_id, {}).setdefault(model, 0)
                out[emp_id][model] += 1
        return out

    def add_template(
        self,
        employee_id: int,
        model: str,
        embedding: np.ndarray,
        quality: float,
        photo_id: str | None = None,
        source: str = "",
        thumb: bytes | None = None,
    ) -> None:
        """Шаблон лица; photo_id/source/thumb — из какого фото он построен (для удаления фото)."""
        emp = self.get(employee_id)
        if emp is None:
            raise KeyError(employee_id)
        if not emp.consent_reference:
            raise PermissionError(
                "Нет документированного согласия на обработку биометрических данных"
            )
        vec = np.asarray(embedding, dtype=np.float32).ravel()
        with self.db.session() as s:
            s.add(
                FaceTemplate(
                    employee_id=employee_id,
                    model=model,
                    embedding=self.cipher.encrypt(vec.tobytes()),
                    dim=int(vec.size),
                    encrypted=int(self.cipher.enabled),
                    quality=float(quality),
                    photo_id=photo_id,
                    source=source[:200],
                    thumb=self.cipher.encrypt(thumb) if thumb else None,
                )
            )
            s.commit()

    def face_photos(self, employee_id: int) -> list[dict]:
        """Фото лица сотрудника, по которым построены шаблоны, — от новых к старым.

        Шаблоны разных моделей из одного фото объединяются (общий photo_id). Шаблоны, у которых
        нет photo_id (построены до 0.6.0), показываются каждый отдельно: key = «tpl<id>».
        thumb — миниатюра лица JPEG (расшифрованная) или None, если её нет."""
        groups: dict[str, dict] = {}
        with self.db.session() as s:
            rows = s.scalars(
                select(FaceTemplate)
                .where(FaceTemplate.employee_id == employee_id)
                .order_by(FaceTemplate.created_at.desc(), FaceTemplate.id.desc())
            )
            for t in rows:
                key = t.photo_id or f"tpl{t.id}"
                g = groups.setdefault(
                    key,
                    {
                        "key": key,
                        "source": t.source or "",
                        "created_at": t.created_at,
                        "models": {},
                        "quality": 0.0,
                        "thumb": None,
                    },
                )
                g["models"][t.model] = g["models"].get(t.model, 0) + 1
                g["quality"] = max(g["quality"], float(t.quality or 0.0))
                if g["thumb"] is None and t.thumb:
                    try:
                        g["thumb"] = self.cipher.decrypt(t.thumb, bool(t.encrypted))
                    except Exception:  # noqa: BLE001 — другой ключ: шаблон есть, миниатюры нет
                        logger.warning("Миниатюра лица не расшифрована", extra={"template": t.id})
        return list(groups.values())

    def delete_face_photo(self, employee_id: int, key: str) -> int:
        """Удаляет шаблоны (всех моделей), построенные по одному фото; возвращает их число."""
        with self.db.session() as s:
            q = select(FaceTemplate).where(FaceTemplate.employee_id == employee_id)
            if key.startswith("tpl") and key[3:].isdigit():
                q = q.where(FaceTemplate.id == int(key[3:]), FaceTemplate.photo_id.is_(None))
            else:
                q = q.where(FaceTemplate.photo_id == key)
            rows = list(s.scalars(q))
            for r in rows:
                s.delete(r)
            s.commit()
        if rows:
            logger.info(
                "Фото лица сотрудника удалено", extra={"employee_id": employee_id, "n": len(rows)}
            )
        return len(rows)

    def load_gallery(self, model: str):
        from src.recognition.face_recognizer import GalleryEntry

        entries: dict[int, list[np.ndarray]] = {}
        names: dict[int, str] = {}
        with self.db.session() as s:
            rows = s.execute(
                select(FaceTemplate, Employee.name)
                .join(Employee)
                .where(FaceTemplate.model == model)
            )
            for tpl, name in rows:
                vec = np.frombuffer(
                    self.cipher.decrypt(tpl.embedding, bool(tpl.encrypted)), dtype=np.float32
                )
                entries.setdefault(tpl.employee_id, []).append(vec)
                names[tpl.employee_id] = name
        return [GalleryEntry(eid, names[eid], np.stack(vecs)) for eid, vecs in entries.items()]

    def delete_templates(self, employee_id: int, model: str | None = None) -> int:
        with self.db.session() as s:
            q = select(FaceTemplate).where(FaceTemplate.employee_id == employee_id)
            if model:
                q = q.where(FaceTemplate.model == model)
            rows = list(s.scalars(q))
            for r in rows:
                s.delete(r)
            s.commit()
            return len(rows)

    def delete(self, employee_id: int) -> bool:
        """Удаляет сотрудника, его шаблоны и фотографии (право на удаление биометрии)."""
        with self.db.session() as s:
            emp = s.get(Employee, employee_id)
            if emp is None:
                return False
            s.delete(emp)
            s.commit()
        for folder in (self.employee_photo_dir(employee_id), self.consent_dir(employee_id)):
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
        logger.info("Сотрудник и биометрические данные удалены", extra={"employee_id": employee_id})
        return True

    def employee_photo_dir(self, employee_id: int) -> Path:
        return self.faces_dir / f"employee_{employee_id}"

    # ---------- скан подписанного согласия ----------
    def consent_dir(self, employee_id: int) -> Path:
        return self.consents_dir / f"employee_{employee_id}"

    def add_consent_scan(self, employee_id: int, filename: str, data: bytes) -> str:
        """Сохраняет скан согласия; при заданном ключе шифрования — зашифрованным (.enc).

        Возвращает имя сохранённого файла (по нему скан читается и удаляется)."""
        if self.get(employee_id) is None:
            raise KeyError(employee_id)
        suffix = Path(filename).suffix.lower()
        if suffix not in CONSENT_SUFFIXES:
            raise ValueError("Скан согласия — файл PDF, JPG или PNG")
        if not data:
            raise ValueError("Файл пустой")
        if len(data) > CONSENT_MAX_BYTES:
            raise ValueError(f"Файл больше {CONSENT_MAX_BYTES // 2**20} МБ")
        stem = re.sub(r"[^\w.-]+", "_", Path(filename).stem).strip("._")[:60] or "согласие"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{stem}{suffix}"
        payload = data
        if self.cipher.enabled:
            payload, name = self.cipher.encrypt(data), name + ".enc"
        folder = self.consent_dir(employee_id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(payload)
        logger.info("Скан согласия сохранён", extra={"employee_id": employee_id, "file": name})
        return name

    def consent_scans(self, employee_id: int) -> list[dict]:
        """Сканы согласия сотрудника, новые первыми: имя, исходный тип, размер, время загрузки."""
        folder = self.consent_dir(employee_id)
        if not folder.is_dir():
            return []
        out = []
        for p in folder.iterdir():
            encrypted = p.suffix == ".enc"
            kind = Path(p.stem).suffix.lower() if encrypted else p.suffix.lower()
            if not p.is_file() or kind not in CONSENT_SUFFIXES:
                continue
            out.append(
                {
                    "name": p.name,
                    "kind": kind,
                    "size": p.stat().st_size,
                    "added": datetime.fromtimestamp(p.stat().st_mtime),
                    "encrypted": encrypted,
                }
            )
        return sorted(out, key=lambda r: r["added"], reverse=True)

    def _consent_file(self, employee_id: int, name: str) -> Path:
        path = (
            self.consent_dir(employee_id) / Path(name).name
        )  # только имя, без переходов по папкам
        if not path.is_file():
            raise FileNotFoundError(name)
        return path

    def read_consent_scan(self, employee_id: int, name: str) -> bytes:
        path = self._consent_file(employee_id, name)
        data = path.read_bytes()
        return self.cipher.decrypt(data, True) if path.suffix == ".enc" else data

    def delete_consent_scan(self, employee_id: int, name: str) -> None:
        self._consent_file(employee_id, name).unlink()
        logger.info("Скан согласия удалён", extra={"employee_id": employee_id, "file": name})
