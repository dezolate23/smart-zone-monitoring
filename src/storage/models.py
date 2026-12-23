"""ORM-модели SQLite."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Employee(Base):
    __tablename__ = "employees"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200))
    position: Mapped[str] = mapped_column(String(200), default="")
    consent_reference: Mapped[str | None] = mapped_column(String(300), nullable=True)
    consent_date: Mapped[str | None] = mapped_column(String(40), nullable=True)
    # подразделение из справочника «Подразделения» (0.6.0): фильтр журнала по подразделению
    department_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    templates: Mapped[list[FaceTemplate]] = relationship(
        back_populates="employee", cascade="all, delete-orphan", passive_deletes=True
    )


class FaceTemplate(Base):
    """Биометрический шаблон. Embedding хранится в бинарном виде (опционально — зашифрованным)."""

    __tablename__ = "face_templates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="CASCADE"), index=True
    )
    model: Mapped[str] = mapped_column(String(40), index=True)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    dim: Mapped[int] = mapped_column(Integer)
    encrypted: Mapped[int] = mapped_column(Integer, default=0)
    quality: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    # 0.6.0: из какого фото построен шаблон — чтобы ошибочное фото можно было удалить.
    # Шаблоны разных моделей из одного фото имеют общий photo_id; thumb — миниатюра лица
    # (JPEG, зашифрована тем же ключом, что и шаблон, если encrypted=1).
    photo_id: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    source: Mapped[str] = mapped_column(String(200), default="")
    thumb: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)

    employee: Mapped[Employee] = relationship(back_populates="templates")


class EventRecord(Base):
    __tablename__ = "events"

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    dedup_key: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    run_id: Mapped[str] = mapped_column(String(36), index=True)
    timestamp: Mapped[str | None] = mapped_column(String(40), nullable=True)
    time_type: Mapped[str] = mapped_column(String(20))
    video_position_s: Mapped[float] = mapped_column(Float)
    camera_id: Mapped[int] = mapped_column(Integer, index=True)
    zone_id: Mapped[int] = mapped_column(Integer, index=True)
    zone_name: Mapped[str] = mapped_column(String(100), default="")
    track_id: Mapped[int] = mapped_column(Integer)
    employee_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    employee_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    event_type: Mapped[str] = mapped_column(String(40), index=True)
    access_status: Mapped[str | None] = mapped_column(String(20), nullable=True, index=True)
    recognition_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    zone_method: Mapped[str] = mapped_column(String(30))
    tracker: Mapped[str] = mapped_column(String(30))
    recognition_model: Mapped[str] = mapped_column(String(30), default="")
    strategy: Mapped[str] = mapped_column(String(30), default="")
    frame_path: Mapped[str | None] = mapped_column(String(300), nullable=True)
    review_status: Mapped[str] = mapped_column(String(20), default="pending")
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class User(Base):
    """Учётная запись для входа в интерфейс. Пароль хранится только в виде хэша PBKDF2."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    login: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(200), default="")
    role: Mapped[str] = mapped_column(String(20), default="operator")  # admin | operator
    password_hash: Mapped[str] = mapped_column(String(200))
    must_change_password: Mapped[int] = mapped_column(Integer, default=0)
    active: Mapped[int] = mapped_column(Integer, default=1)
    failed_attempts: Mapped[int] = mapped_column(Integer, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_login: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Camera(Base):
    """Справочник камер. id — номер камеры, которым помечены зоны, запуски и события."""

    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String(100))
    location: Mapped[str] = mapped_column(String(200), default="")
    # адрес видеопотока (rtsp://…) или путь к файлу; может содержать логин и пароль камеры
    source: Mapped[str | None] = mapped_column(Text, nullable=True)
    active: Mapped[int] = mapped_column(Integer, default=1)
    note: Mapped[str] = mapped_column(String(300), default="")
    # камера движется (поворотная, переносная): зоны переносятся вслед за изображением (0.6.0)
    follow_motion: Mapped[int | None] = mapped_column(Integer, nullable=True, default=0)
    # место установки из справочника (0.6.0); location — его название текстом для журнала и API
    location_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Department(Base):
    """Справочник подразделений: цех, участок, служба (0.6.0)."""

    __tablename__ = "departments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(150), unique=True)
    head: Mapped[str] = mapped_column(String(200), default="")  # руководитель
    note: Mapped[str] = mapped_column(String(300), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Location(Base):
    """Место установки камер — подчинено подразделению (0.6.0)."""

    __tablename__ = "locations"
    __table_args__ = (UniqueConstraint("department_id", "name", name="uq_location_department"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    department_id: Mapped[int] = mapped_column(
        ForeignKey("departments.id", ondelete="RESTRICT"), index=True
    )
    name: Mapped[str] = mapped_column(String(200))
    note: Mapped[str] = mapped_column(String(300), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PermitType(Base):
    """Справочник видов допусков: «Электробезопасность, группа IV», «Работы на высоте» и т. п."""

    __tablename__ = "permit_types"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(150), unique=True)
    description: Mapped[str] = mapped_column(String(300), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EmployeePermit(Base):
    """Допуск конкретного сотрудника: вид, удостоверение, срок действия (valid_to=None — бессрочно)."""

    __tablename__ = "employee_permits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("employees.id", ondelete="CASCADE"), index=True
    )
    permit_type_id: Mapped[int] = mapped_column(
        ForeignKey("permit_types.id", ondelete="CASCADE"), index=True
    )
    number: Mapped[str] = mapped_column(String(100), default="")
    valid_from: Mapped[str | None] = mapped_column(String(10), nullable=True)  # ГГГГ-ММ-ДД
    valid_to: Mapped[str | None] = mapped_column(String(10), nullable=True)
    note: Mapped[str] = mapped_column(String(300), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ZoneRecord(Base):
    """Опасная зона (с версии 0.5.0 хранится в БД; config/zones.yaml — резервная копия)."""

    __tablename__ = "zones"

    zone_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String(100))
    camera_id: Mapped[int] = mapped_column(Integer, index=True)
    polygon: Mapped[list] = mapped_column(JSON)
    allowed_employee_ids: Mapped[list] = mapped_column(JSON, default=list)
    required_permit_ids: Mapped[list] = mapped_column(JSON, default=list)
    hazard: Mapped[str] = mapped_column(String(150), default="")
    responsible: Mapped[str] = mapped_column(String(200), default="")
    dwell_threshold_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    active: Mapped[int] = mapped_column(Integer, default=1)
    # 0.6.0: секунда опорного кадра основного контура и ручные поправки [{time_s, polygon}]
    reference_time_s: Mapped[float | None] = mapped_column(Float, nullable=True, default=0.0)
    keyframes: Mapped[list | None] = mapped_column(JSON, nullable=True, default=list)
    # эталонное видео разметки (путь относительно data/videos)
    reference_video: Mapped[str | None] = mapped_column(String(500), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AppMeta(Base):
    """Служебные отметки (например, что зоны уже перенесены из YAML)."""

    __tablename__ = "app_meta"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(300), default="")


class ProcessingRun(Base):
    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source: Mapped[str] = mapped_column(Text)
    camera_id: Mapped[int] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    stats: Mapped[dict] = mapped_column(JSON, default=dict)
    output_video: Mapped[str | None] = mapped_column(Text, nullable=True)


class ExperimentMetric(Base):
    """Журнал экспериментов: одна строка — показатели одного метода (модели) в одном запуске
    сравнения. Пишется бенчмарками (сейчас — сравнением моделей лиц), читается разделом
    «Эксперименты»: таблица журнала, графики сравнения и динамика между запусками."""

    __tablename__ = "experiment_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(36), index=True)  # общий для моделей одного запуска
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    experiment: Mapped[str] = mapped_column(String(50), index=True)  # compare_faces, …
    method: Mapped[str] = mapped_column(String(50))  # модель / метод
    status: Mapped[str] = mapped_column(String(200), default="ok")
    dataset: Mapped[str] = mapped_column(Text, default="")
    data_kind: Mapped[str] = mapped_column(String(20), default="")  # real / demo / photos / video
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
