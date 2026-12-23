"""Загрузка и валидация YAML-конфигурации.

Все относительные пути разрешаются от корня проекта (родитель каталога ``config``),
поэтому приложение не зависит от текущего рабочего каталога.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(os.environ.get("SZM_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


def load_dotenv(path: Path) -> None:
    """Минимальный загрузчик .env (KEY=VALUE) без внешних зависимостей.

    Уже заданные переменные окружения приоритетнее; пустые значения пропускаются.
    В Docker тот же файл подключается через env_file.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (x.strip() for x in line.split("=", 1))
        value = value.strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


load_dotenv(PROJECT_ROOT / ".env")

ZoneMethodName = Literal["center", "bottom_center", "area_overlap", "ankles"]
TrackerName = Literal["bytetrack", "botsort"]
FaceModelName = Literal["sface", "auraface", "intel0095", "arcface", "mobilefacenet", "dlib"]
StrategyName = Literal["every_frame", "on_entry", "best_frame"]


class VideoSettings(BaseModel):
    source: str = "data/videos/test.mp4"
    camera_id: int = 1
    process_fps: float = Field(5.0, gt=0, le=60)
    start_time: str | None = None
    rtsp_reconnect_attempts: int = 10
    rtsp_reconnect_delay_seconds: float = 2.0
    gap_threshold_seconds: float = 2.0


class DetectionSettings(BaseModel):
    # RTMDet-tiny (OpenMMLab, Apache-2.0) в ONNX; файл .pt — модель Ultralytics YOLO
    model: str = "models/rtmdet_tiny_coco.onnx"
    pose_model: str = "models/yolo11n-pose.pt"
    # уверенность RTMDet в среднем на ~0,1 ниже, чем у YOLO11n на тех же людях
    confidence: float = Field(0.35, ge=0, le=1)
    iou_threshold: float = Field(0.65, ge=0, le=1)  # как у авторов RTMDet
    pose_confidence: float = Field(0.5, ge=0, le=1)  # модель позы YOLO11n-pose
    pose_iou_threshold: float = Field(0.45, ge=0, le=1)
    imgsz: int = 640  # только для моделей YOLO; у RTMDet размер входа задан в ONNX (640)
    device: str = "auto"


class BotSortSettings(BaseModel):
    gmc_method: str = "sparseOptFlow"
    proximity_thresh: float = 0.5
    appearance_thresh: float = 0.25
    with_reid: bool = False


class TrackingSettings(BaseModel):
    algorithm: TrackerName = "bytetrack"
    persist: bool = True
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    match_thresh: float = 0.8
    track_buffer_seconds: float = 2.0
    history_length: int = 50
    botsort: BotSortSettings = BotSortSettings()


class MotionSettings(BaseModel):
    """Компенсация движения камеры: зоны переносятся вслед за изображением (src/zones/zone_motion.py).
    Включается для камеры в справочнике («Камера движется») или параметром обработки."""

    model: Literal["affine", "homography"] = "affine"  # affine = сдвиг, поворот, масштаб
    work_width: int = Field(640, ge=160, le=1920)  # ширина кадра для поиска особых точек
    max_features: int = Field(1000, ge=100)
    # flann — быстрый приближённый поиск (LSH); bf — полный перебор (точнее при малом числе точек)
    matcher: Literal["flann", "bf"] = "flann"
    ratio_test: float = Field(0.75, gt=0, lt=1)  # тест Лоу при сопоставлении точек
    ransac_threshold_px: float = Field(4.0, gt=0)
    min_inliers: int = Field(20, ge=6)  # меньше — оценка ненадёжна, берётся предыдущая
    max_scale_change: float = Field(0.5, gt=0, lt=1)  # допустимое изменение масштаба (±50 %)


class ZoneSettings(BaseModel):
    file: str = "config/zones.yaml"
    method: ZoneMethodName = "bottom_center"
    dwell_threshold_seconds: float = Field(3.0, ge=0)
    # событие zone_intrusion в момент, когда ноги впервые оказались в зоне (до порога)
    immediate_entry_event: bool = True
    exit_grace_period_seconds: float = Field(0.5, ge=0)
    boundary_tolerance_px: float = Field(5.0, ge=0)
    area_overlap_threshold: float = Field(0.3, gt=0, le=1)
    ankle_keypoint_confidence: float = 0.5
    ankle_mode: Literal["any", "all"] = "any"
    max_zones_per_camera: int = Field(3, ge=1)
    lost_track_timeout_seconds: float = 1.0
    reassociation_window_seconds: float = 5.0
    reassociation_distance_ratio: float = 0.08
    occlusion_handling: bool = True
    occlusion_tolerance_ratio: float = 0.02  # доля высоты кадра
    occlusion_max_hold_seconds: float = 30.0
    motion: MotionSettings = MotionSettings()


class FaceModelSettings(BaseModel):
    path: str | None = None
    threshold: float | None = None


class RecognitionSettings(BaseModel):
    enabled: bool = True
    # SFace (OpenCV Zoo), AuraFace (fal.ai), Intel 0095 (Open Model Zoo) — Apache-2.0, разрешено
    # коммерческое применение; ArcFace и MobileFaceNet (InsightFace) — только некоммерческие
    # исследования. Описания — src/recognition/face_models_info.py
    model: FaceModelName = "sface"
    strategy: StrategyName = "best_frame"
    face_detector_model: str = "models/face_detection_yunet_2023mar.onnx"
    face_detector_confidence: float = 0.7
    # лица 28–60 px (камера далеко) распознаются: область головы увеличивается перед поиском,
    # лицо выравнивается бикубически; ниже ~28 px шаблон ArcFace уже ненадёжен
    min_face_size: int = 28
    min_sharpness: float = 40.0
    max_yaw_ratio: float = 0.35
    good_quality_score: float = 0.75
    max_recognitions_per_track: int = 3
    retry_interval_seconds: float = 1.0
    match_margin: float = 0.05
    uncertainty_band: float = 0.08
    thresholds_file: str = "outputs/benchmarks/face_thresholds.json"
    models: dict[str, FaceModelSettings] = Field(default_factory=dict)


class StorageSettings(BaseModel):
    database_url: str = "sqlite:///data/szm.db"
    events_jsonl: str = "outputs/events/events.jsonl"
    decisions_jsonl: str = "outputs/events/decisions.jsonl"
    faces_dir: str = "data/faces"
    store_face_photos: bool = False
    # сканы подписанных согласий на обработку биометрии (PDF/JPG/PNG), по папке на сотрудника
    consents_dir: str = "data/consents"
    encryption_key_env: str = "SZM_FERNET_KEY"


class LoggingSettings(BaseModel):
    level: str = "INFO"
    format: Literal["json", "text"] = "json"
    save_events: bool = True


class OutputSettings(BaseModel):
    dir: str = "outputs"
    save_video: bool = True
    save_frames: bool = True
    save_json: bool = True
    draw_history: bool = True
    # кодек обработанного видео (src/visualization/video_visualizer.py, VIDEO_CODECS):
    # h264_windows — встроенный кодировщик Windows (быстро); vp8 / vp9 — WebM без патентных
    # отчислений (медленно, для Linux); mp4v — быстро, но браузер не покажет
    video_codec: Literal["h264_windows", "vp8", "vp9", "mp4v"] = "h264_windows"
    transcode_h264: bool = True  # устарело (до 0.6.0); false равносильно video_codec: mp4v

    @property
    def effective_codec(self) -> str:
        return self.video_codec if self.transcode_h264 else "mp4v"


class ApiSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000


class BenchmarkSettings(BaseModel):
    seed: int = 42
    manifest: str = "data/annotations/manifest.yaml"
    output_dir: str = "outputs/benchmarks"
    event_match_tolerance_seconds: float = 2.0


class AuthSettings(BaseModel):
    """Вход в интерфейс по логину и паролю (роли «администратор» и «оператор»)."""

    enabled: bool = True  # false — интерфейс открыт без входа (как до версии 0.4.0)
    session_timeout_minutes: int = Field(60, ge=1)  # бездействие дольше — повторный вход
    max_failed_attempts: int = Field(5, ge=1)  # неверных паролей подряд до блокировки
    lockout_minutes: int = Field(5, ge=1)
    min_password_length: int = Field(8, ge=6)


class AdminSettings(BaseModel):
    # пароль панели из .env (приоритетнее пароля, заданного в самой панели); нет ни того,
    # ни другого — панель открыта без пароля
    password_env: str = "SZM_ADMIN_PASSWORD"
    dir: str = "data/admin"  # снимки версий, журнал операций, аварийный скрипт отката
    max_snapshots: int = Field(10, ge=1)
    transfer_dir: str = "data/transfer"  # готовые архивы переноса
    max_download_mb: int = 2048  # больше — архив скачивается с диска, а не через браузер


class Settings(BaseModel):
    video: VideoSettings = VideoSettings()
    detection: DetectionSettings = DetectionSettings()
    tracking: TrackingSettings = TrackingSettings()
    zones: ZoneSettings = ZoneSettings()
    recognition: RecognitionSettings = RecognitionSettings()
    storage: StorageSettings = StorageSettings()
    logging: LoggingSettings = LoggingSettings()
    output: OutputSettings = OutputSettings()
    api: ApiSettings = ApiSettings()
    benchmark: BenchmarkSettings = BenchmarkSettings()
    admin: AdminSettings = AdminSettings()
    auth: AuthSettings = AuthSettings()

    @field_validator("video", mode="before")
    @classmethod
    def _coerce_source(cls, value: object) -> object:
        if isinstance(value, dict) and isinstance(value.get("source"), int):
            value = {**value, "source": str(value["source"])}
        return value

    def copy_with(self, **sections: dict) -> Settings:
        """Копия настроек с частично переопределёнными секциями (для экспериментов)."""
        data = self.model_dump()
        for section, overrides in sections.items():
            data[section] = {**data[section], **overrides}
        return Settings.model_validate(data)


def resolve_path(path: str | os.PathLike[str] | None) -> Path | None:
    """Относительный путь → абсолютный от корня проекта."""
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def database_url(settings: Settings) -> str:
    url = settings.storage.database_url
    prefix = "sqlite:///"
    if url.startswith(prefix) and not url.startswith(prefix + "/") and ":memory:" not in url:
        db_path = resolve_path(url[len(prefix) :])
        assert db_path is not None
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return prefix + db_path.as_posix()
    return url


USER_SETTINGS_NAME = "user_settings.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _config_path(path: str | os.PathLike[str] | None) -> Path:
    # В чистом клоне рабочие настройки ещё не созданы.
    if not path and "SZM_CONFIG" not in os.environ and not DEFAULT_CONFIG.exists():
        example = DEFAULT_CONFIG.with_name("config.example.yaml")
        if example.is_file():
            return example
    config_path = Path(path or os.environ.get("SZM_CONFIG", DEFAULT_CONFIG))
    return config_path if config_path.is_absolute() else PROJECT_ROOT / config_path


def user_settings_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Файл настроек, сохранённых из интерфейса (страница «Настройки»), — рядом с config.yaml."""
    return _config_path(path).parent / USER_SETTINGS_NAME


def load_settings(path: str | os.PathLike[str] | None = None) -> Settings:
    """config.yaml + поверх него user_settings.yaml (то, что пользователь изменил в интерфейсе)."""
    config_path = _config_path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {config_path}")
    with config_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    user = user_settings_path(path)
    if user.is_file():
        with user.open(encoding="utf-8") as fh:
            raw = _deep_merge(raw, yaml.safe_load(fh) or {})
    return Settings.model_validate(raw)


def save_user_settings(sections: dict, path: str | os.PathLike[str] | None = None) -> Settings:
    """Сохраняет изменённые в интерфейсе секции в user_settings.yaml и возвращает новые настройки.

    Комментарии и остальное содержимое config.yaml не трогаются. Значения проверяются до записи.
    """
    target = user_settings_path(path)
    current = {}
    if target.is_file():
        current = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    merged = _deep_merge(current, sections)
    with _config_path(path).open(encoding="utf-8") as fh:
        base = yaml.safe_load(fh) or {}
    Settings.model_validate(_deep_merge(base, merged))  # ошибка — до записи файла
    _write_user_settings(target, merged)
    return load_settings(path)


def _write_user_settings(target: Path, data: dict) -> None:
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        "# Настройки, изменённые в интерфейсе (страницы «Настройки» и «Эксперименты»). Имеют\n"
        "# приоритет над config.yaml. Удалите файл, чтобы вернуть значения из config.yaml.\n"
        + yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    os.replace(tmp, target)


def reset_user_section(section: str, path: str | os.PathLike[str] | None = None) -> Settings:
    """Убирает из user_settings.yaml один раздел (например, «zones») — для него снова действуют
    значения config.yaml; остальные изменённые в интерфейсе настройки сохраняются."""
    target = user_settings_path(path)
    if target.is_file():
        current = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        if section in current:
            current.pop(section)
            if current:
                _write_user_settings(target, current)
            else:
                target.unlink()
    return load_settings(path)
