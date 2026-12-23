"""Чтение видеофайлов (MP4/AVI/MKV), RTSP-потоков и камер с прореживанием по времени."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2

from src.core.settings import VideoSettings, resolve_path
from src.core.types import FrameData

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov"}


class VideoSourceError(RuntimeError):
    """Источник видео недоступен или повреждён."""


@dataclass
class VideoInfo:
    source: str
    is_stream: bool
    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps and self.frame_count > 0 else 0.0


def _is_stream(source: str) -> bool:
    return source.isdigit() or source.lower().startswith(
        ("rtsp://", "rtmp://", "http://", "https://")
    )


class VideoProcessor:
    """Итератор по кадрам с прореживанием до ``process_fps``.

    Для файлов время берётся из позиции кадра (frame_index / fps), а не из числа
    обработанных кадров — так пороги в секундах корректны при любом ``process_fps``.
    Для потоков используется монотонное время с момента подключения; при обрыве
    выполняется переподключение, а длительность разрыва передаётся в ``FrameData.gap_before_s``.
    """

    def __init__(
        self, settings: VideoSettings, source: str | None = None, camera_id: int | None = None
    ):
        self.settings = settings
        raw_source = str(source if source is not None else settings.source)
        self.is_stream = _is_stream(raw_source)
        if self.is_stream:
            self.source = raw_source
        else:
            path = resolve_path(raw_source)
            assert path is not None
            if not path.exists():
                raise VideoSourceError(f"Видеофайл не найден: {path}")
            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                raise VideoSourceError(f"Неподдерживаемый формат: {path.suffix}")
            self.source = str(path)
        self.camera_id = camera_id if camera_id is not None else settings.camera_id
        self.process_fps = settings.process_fps
        self._cap: cv2.VideoCapture | None = None
        self.info = self._open()
        self.start_time = self._parse_start_time(settings.start_time)

    @staticmethod
    def _parse_start_time(value: str | None) -> datetime | None:
        if not value:
            return None
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

    def _open(self) -> VideoInfo:
        src: str | int = int(self.source) if self.source.isdigit() else self.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise VideoSourceError(f"Не удалось открыть источник видео: {self.source}")
        self._cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 0 or fps > 240:
            logger.warning(
                "FPS источника не определён, принимается 25", extra={"source": self.source}
            )
            fps = 25.0
        return VideoInfo(
            source=self.source,
            is_stream=self.is_stream,
            fps=float(fps),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.is_stream else -1,
        )

    def _reconnect(self) -> bool:
        for attempt in range(1, self.settings.rtsp_reconnect_attempts + 1):
            logger.warning("Потеря видеосигнала, переподключение", extra={"attempt": attempt})
            if self._cap is not None:
                self._cap.release()
            time.sleep(self.settings.rtsp_reconnect_delay_seconds)
            try:
                self.info = self._open()
                logger.info("Видеосигнал восстановлен", extra={"attempt": attempt})
                return True
            except VideoSourceError:
                continue
        return False

    def frames(self, max_seconds: float | None = None) -> Iterator[FrameData]:
        assert self._cap is not None
        step = 1.0 / self.process_fps
        next_t = 0.0
        frame_index = -1
        stream_t0 = time.monotonic()
        last_t: float | None = None
        pending_gap = 0.0
        while True:
            ok, image = self._cap.read()
            if not ok or image is None:
                if self.is_stream:
                    lost_at = time.monotonic()
                    if not self._reconnect():
                        logger.error("Источник недоступен, обработка остановлена")
                        return
                    pending_gap += time.monotonic() - lost_at
                    continue
                return
            frame_index += 1
            if self.is_stream:
                t = time.monotonic() - stream_t0
                wall = datetime.now(timezone.utc)
                time_type = "wall_clock"
            else:
                pos_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
                t = frame_index / self.info.fps
                # если контейнер даёт корректные метки (VFR), используем их
                if pos_ms and pos_ms > 0 and abs(pos_ms / 1000.0 - t) < 5.0:
                    t = pos_ms / 1000.0
                wall = self.start_time + timedelta(seconds=t) if self.start_time else None
                time_type = "video_derived" if wall else "video_position"
            if max_seconds is not None and t > max_seconds:
                return
            if t + 1e-6 < next_t:
                continue
            next_t += step
            if next_t <= t:  # пропуск после разрыва — не догоняем пачкой кадров
                next_t = t + step
            gap = pending_gap
            if last_t is not None and t - last_t > self.settings.gap_threshold_seconds:
                gap = max(gap, t - last_t)
            pending_gap = 0.0
            last_t = t
            yield FrameData(
                image=image,
                frame_index=frame_index,
                timestamp_s=t,
                camera_id=self.camera_id,
                wall_time=wall,
                time_type=time_type,
                gap_before_s=gap,
            )

    def read_frame_at(self, seconds: float = 0.0):
        """Один кадр для редактора зон."""
        assert self._cap is not None
        if not self.is_stream:
            self._cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
        ok, image = self._cap.read()
        return image if ok else None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoProcessor:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def grab_preview_frame(source: str | Path, seconds: float = 0.0):
    vp = VideoProcessor(VideoSettings(source=str(source)))
    try:
        return vp.read_frame_at(seconds)
    finally:
        vp.release()
