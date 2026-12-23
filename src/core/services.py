"""Общий слой сервисов для API и UI: настройки, БД, зоны, сотрудники, фоновые задачи обработки."""

from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.logging_setup import setup_logging
from src.core.settings import Settings, load_settings, resolve_path
from src.storage.database import Database, EmployeeRepository
from src.storage.event_logger import summarize_entries
from src.storage.models import ProcessingRun
from src.zones.zone_manager import ZoneManager

logger = logging.getLogger(__name__)


@dataclass
class Job:
    job_id: str
    source: str
    params: dict[str, Any]
    status: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    live: LiveState | None = field(default=None, repr=False)

    def public(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k not in ("cancel", "live")}

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")


@dataclass
class LiveState:
    """Что видно во время обработки камеры: последний кадр, кто в зоне, события."""

    t: float = 0.0
    progress: float = 0.0
    fps: float | None = None
    people: int = 0
    frame_jpeg: bytes | None = None
    inside: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)  # события этого запуска
    entries: int = 0  # входов в зоны (сигнал zone_intrusion — сразу при входе)
    violations: int = 0  # из них без подтверждённого допуска (summarize_entries)
    last_entry: dict[str, Any] | None = None
    alarm_until: float = 0.0  # time.monotonic(): эмблема держится и после короткого входа

    ALARM_HOLD_S = 8.0

    @property
    def alarm(self) -> bool:
        """Человек в опасной зоне сейчас или вошёл в неё в последние секунды."""
        return bool(self.inside) or time.monotonic() < self.alarm_until

    def update(self, info: dict[str, Any], max_width: int = 960) -> None:
        self.t, self.progress = info.get("t", self.t), info.get("progress", self.progress)
        self.fps, self.people = info.get("fps"), info.get("people", self.people)
        self.inside = list(info.get("inside") or [])
        new = list(info.get("new_events") or [])
        for ev in new:
            self.events.append(ev)
            if ev.get("event_type") == "zone_intrusion":
                self.last_entry = ev
                self.alarm_until = time.monotonic() + self.ALARM_HOLD_S
        if new:  # то же правило, что в журнале и в итогах запуска
            summary = summarize_entries(self.events)
            self.entries, self.violations = summary["entries"], summary["violations"]
        img = info.get("frame")
        if img is not None:
            h, w = img.shape[:2]
            if w > max_width:
                img = cv2.resize(img, (max_width, int(h * max_width / w)))
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self.frame_jpeg = buf.tobytes()


class AppContext:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        setup_logging(self.settings.logging.level, self.settings.logging.format)
        self.db = Database.from_settings(self.settings)
        from src.storage.directories import (
            CameraRepository,
            OrgRepository,
            PermitRepository,
            migrate_directories,
        )

        # зоны хранятся в БД; config/zones.yaml — резервная копия (и источник при первом запуске)
        zones_file = resolve_path(self.settings.zones.file)
        migrate_directories(self.db, zones_file, self.settings.video.camera_id)
        self.zones = ZoneManager(zones_file, self.settings.zones.max_zones_per_camera, db=self.db)
        self.cameras = CameraRepository(self.db, zones_file)
        self.org = OrgRepository(self.db, zones_file, self.cameras)
        self.permits = PermitRepository(self.db)
        self.employees = EmployeeRepository(self.db, self.settings)
        self.jobs: dict[str, Job] = {}
        self.camera_jobs: dict[int, str] = {}  # камера → её последняя обработка
        from src.admin.users import UserRepository

        self.users = UserRepository(
            self.db,
            self.settings.auth,
            resolve_path(self.settings.admin.dir) / "auth_log.jsonl",
        )
        self._recognizers: dict[str, Any] = {}
        self._lock = threading.Lock()

    def apply_settings(self, settings: Settings) -> None:
        """Новые настройки (страница «Настройки») действуют со следующей обработки, без перезапуска."""
        self.settings = settings
        self.employees.settings = settings
        self.users.settings = settings.auth
        self.zones.max_zones_per_camera = settings.zones.max_zones_per_camera

    # ---------- распознавание / регистрация ----------
    def recognizer(self, model: str):
        from src.recognition.face_recognizer import FaceRecognizer

        with self._lock:
            if model not in self._recognizers:
                s = self.settings.recognition.model_copy(update={"model": model})
                self._recognizers[model] = FaceRecognizer(s, model)
            return self._recognizers[model]

    def enroll_photos(
        self,
        employee_id: int,
        images: list[bytes],
        models: list[str],
        names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Строит шаблоны по фотографиям.

        С каждым шаблоном запоминается, из какого фото он построен (имя файла, миниатюра лица
        128×128), — ошибочное фото можно удалить вместе с его шаблонами. Полные фото сохраняются
        на диск только при store_face_photos."""
        from src.recognition.event_enroll import face_thumb, thumb_jpeg

        emp = self.employees.get(employee_id)
        if emp is None:
            raise KeyError(f"Сотрудник {employee_id} не найден")
        if not emp.consent_reference:
            raise PermissionError("Нет документированного согласия на обработку биометрии")
        report: dict[str, Any] = {"added": {}, "errors": []}
        decoded = []
        photo_ids: dict[int, str] = {}
        thumbs: dict[int, bytes] = {}

        def label(i: int) -> str:
            return names[i] if names and i < len(names) and names[i] else f"фото {i + 1}"

        for i, data in enumerate(images):
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                report["errors"].append(f"{label(i)}: не удалось декодировать изображение")
                continue
            decoded.append((i, img))
            photo_ids[i] = uuid.uuid4().hex[:16]
            if self.settings.storage.store_face_photos:
                d = self.employees.employee_photo_dir(employee_id)
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{uuid.uuid4().hex[:8]}.jpg"), img)
        for model in models:
            try:
                rec = self.recognizer(model)
            except Exception as exc:  # noqa: BLE001
                report["errors"].append(f"{model}: {exc}")
                continue
            added = 0
            for i, img in decoded:
                try:
                    emb, quality, face = rec.enroll_face(img)
                except ValueError as exc:
                    report["errors"].append(f"{model}, {label(i)}: {exc}")
                    continue
                if i not in thumbs:
                    try:
                        thumbs[i] = thumb_jpeg(face_thumb(img, face.bbox))
                    except (ValueError, cv2.error):
                        thumbs[i] = b""
                self.employees.add_template(
                    employee_id,
                    model,
                    emb,
                    quality.score,
                    photo_id=photo_ids[i],
                    source=label(i),
                    thumb=thumbs[i] or None,
                )
                added += 1
            report["added"][model] = added
            rec.set_gallery(self.employees.load_gallery(model))
        return report

    def event_face_candidates(self, row: dict[str, Any], model: str | None = None) -> list:
        """Лица из исходного видео вокруг момента события — для шаблона сотрудника."""
        from src.core.pipeline import get_detector
        from src.recognition.event_enroll import faces_from_video

        run_id = row.get("run_id")
        with self.db.session() as s:
            run = s.get(ProcessingRun, run_id) if run_id else None
            source = run.source if run is not None else None
        if not source:
            raise ValueError("Не найден запуск обработки, к которому относится событие")
        if "://" in source:
            raise ValueError(
                "Событие получено с потока камеры — исходного видео нет. Загрузите фото лица в "
                "«Сотрудниках»."
            )
        if not Path(source).is_file():
            raise ValueError(f"Исходное видео удалено или перемещено: {source}")
        rec = self.recognizer(model or self.settings.recognition.model)
        detector = get_detector(self.settings, use_pose=False)
        return faces_from_video(source, float(row.get("video_position_s") or 0.0), detector, rec)

    def enroll_candidates(
        self,
        employee_id: int,
        candidates: list,
        model: str | None = None,
        source: str | None = None,
    ) -> int:
        """Шаблоны сотрудника из выбранных лиц видео; галерея распознавателя обновляется сразу."""
        model = model or self.settings.recognition.model
        emp = self.employees.get(employee_id)
        if emp is None:
            raise KeyError(f"Сотрудник {employee_id} не найден")
        if not emp.consent_reference:
            raise PermissionError("Нет документированного согласия на обработку биометрии")
        from src.recognition.event_enroll import thumb_jpeg

        for c in candidates:
            image, t = getattr(c, "image", None), getattr(c, "t", None)
            thumb = None
            if image is not None:
                try:
                    thumb = thumb_jpeg(image)
                except (ValueError, cv2.error):
                    thumb = None
            where = source or "кадр видео"
            self.employees.add_template(
                employee_id,
                model,
                c.embedding,
                c.quality,
                photo_id=uuid.uuid4().hex[:16],
                source=f"{where}, {t:.1f} с" if t is not None else where,
                thumb=thumb,
            )
        self.recognizer(model).set_gallery(self.employees.load_gallery(model))
        return len(candidates)

    def delete_face_photo(self, employee_id: int, key: str) -> int:
        """Удаляет фото лица сотрудника (шаблоны всех моделей из него) и обновляет галереи."""
        n = self.employees.delete_face_photo(employee_id, key)
        if n:
            self.refresh_galleries()
        return n

    def refresh_galleries(self) -> None:
        """Перечитать шаблоны во всех загруженных распознавателях (после удаления шаблонов)."""
        for model, rec in self._recognizers.items():
            rec.set_gallery(self.employees.load_gallery(model))

    def delete_employee(self, employee_id: int) -> bool:
        ok = self.employees.delete(employee_id)
        if ok:
            self.zones.remove_employee(employee_id)
            for model, rec in self._recognizers.items():
                rec.set_gallery(self.employees.load_gallery(model))
        return ok

    def delete_permit_type(self, type_id: int) -> int:
        """Вид допуска удаляется вместе с выданными допусками и из требований зон."""
        n = self.permits.delete_type(type_id)
        self.zones.remove_permit_type(type_id)
        return n

    # ---------- обработка видео ----------
    @cached_property
    def uploads_dir(self) -> Path:
        p = resolve_path("data/videos")
        assert p is not None
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save_upload(self, filename: str, data: bytes) -> Path:
        safe = Path(filename).name.replace(" ", "_")
        path = self.uploads_dir / safe
        path.write_bytes(data)
        return path

    def run_pipeline(
        self, source: str, params: dict[str, Any], progress=None, should_stop=None, live=None
    ):
        from src.core.pipeline import Pipeline, PipelineOptions

        opts = PipelineOptions.from_settings(
            self.settings, **{k: v for k, v in params.items() if k != "camera_id"}
        )
        recognizer = None
        if opts.recognition_enabled:
            recognizer = self.recognizer(opts.recognition_model)
            recognizer.set_gallery(self.employees.load_gallery(opts.recognition_model))
        pipe = Pipeline(
            self.settings, opts, zone_manager=self.zones, db=self.db, recognizer=recognizer
        )
        return pipe.run(
            source,
            camera_id=params.get("camera_id"),
            progress=progress,
            should_stop=should_stop,
            live=live,
        )

    # ---------- обработка по камерам (страница «Анализ видео») ----------
    def camera_job(self, camera_id: int) -> Job | None:
        """Последняя обработка камеры (идущая или завершённая) в этом запуске системы."""
        job_id = self.camera_jobs.get(int(camera_id))
        return self.jobs.get(job_id) if job_id else None

    def start_camera_job(self, camera_id: int, source: str, params: dict[str, Any]) -> Job:
        """Фоновая обработка камеры с наблюдением; у камеры одновременно одна обработка."""
        with self._lock:
            current = self.camera_job(camera_id)
            if current is not None and current.active:
                raise RuntimeError("Обработка этой камеры уже идёт — сначала остановите её")
            job = self.submit_job(source, {**params, "camera_id": int(camera_id)}, live=True)
            self.camera_jobs[int(camera_id)] = job.job_id
            return job

    def stop_camera_job(self, camera_id: int) -> bool:
        job = self.camera_job(camera_id)
        if job is None or not job.active:
            return False
        job.cancel.set()
        return True

    def submit_job(self, source: str, params: dict[str, Any], live: bool = False) -> Job:
        job = Job(uuid.uuid4().hex, source, params, live=LiveState() if live else None)
        self.jobs[job.job_id] = job

        def _progress(frac: float, info: dict[str, Any]) -> None:
            job.progress, job.info = frac, info

        def _worker() -> None:
            job.status = "running"
            try:
                res = self.run_pipeline(
                    source,
                    params,
                    _progress,
                    job.cancel.is_set,
                    job.live.update if job.live is not None else None,
                )
                job.result = {
                    "run_id": res.run_id,
                    "output_video": res.output_video,
                    "stats": res.stats,
                    "events": res.events,
                }
                job.status = "cancelled" if job.cancel.is_set() else "done"
                job.progress = 1.0
            except Exception as exc:  # noqa: BLE001
                job.status, job.error = "failed", f"{exc}"
                logger.error(
                    "Задача обработки завершилась ошибкой",
                    extra={"job_id": job.job_id, "trace": traceback.format_exc()},
                )
            finally:
                if job.live is not None:
                    job.live.inside = []  # обработка закончилась — «сейчас в зоне» никого

        threading.Thread(target=_worker, daemon=True, name=f"job-{job.job_id[:8]}").start()
        return job


_CTX: AppContext | None = None


def get_context() -> AppContext:
    global _CTX
    if _CTX is None:
        _CTX = AppContext()
    return _CTX
