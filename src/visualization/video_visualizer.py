"""Оверлеи на кадре: зоны, рамки, ID, личность, статус, время в зоне, траектории, FPS.

Подписи рисуются через Pillow — cv2.putText не поддерживает кириллицу.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.core.types import AccessStatus, Track
from src.zones.zone_manager import Zone

logger = logging.getLogger(__name__)

# BGR
STATUS_COLORS: dict[AccessStatus | None, tuple[int, int, int]] = {
    AccessStatus.ALLOWED: (0, 200, 0),  # зелёный
    AccessStatus.DENIED: (0, 0, 255),  # красный
    AccessStatus.UNKNOWN: (0, 140, 255),  # оранжевый
    AccessStatus.UNCERTAIN: (0, 230, 255),  # жёлтый
    None: (200, 200, 200),  # вне зоны / статус ещё не определён
}
ZONE_COLOR = (40, 40, 230)


@lru_cache(maxsize=8)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    try:
        import matplotlib

        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf")
    except Exception:  # noqa: BLE001
        pass
    candidates += [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


@dataclass
class TrackOverlay:
    track: Track
    status: AccessStatus | None
    label: str
    dwell_s: float = 0.0


class VideoVisualizer:
    def __init__(self, draw_history: bool = True):
        self.draw_history = draw_history

    def draw(
        self,
        image: np.ndarray,
        zones: list[Zone],
        overlays: list[TrackOverlay],
        fps: float | None = None,
        header: str = "",
        polygons: dict[int, list[tuple[float, float]]] | None = None,
    ) -> np.ndarray:
        """``polygons`` — контуры зон на этом кадре (движущаяся камера, ручные поправки);
        если не заданы — основной контур зоны."""
        out = image.copy()
        h, w = out.shape[:2]
        scale = max(0.6, w / 1280)
        thick = max(1, int(2 * scale))
        texts: list[tuple[tuple[int, int], str, tuple[int, int, int], int]] = []

        def zone_pts(zone: Zone) -> np.ndarray:
            poly = (polygons or {}).get(zone.zone_id, zone.polygon)
            return np.array([[x * w, y * h] for x, y in poly], dtype=np.int32)

        layer = out.copy()
        for zone in zones:
            cv2.fillPoly(layer, [zone_pts(zone)], ZONE_COLOR)
        cv2.addWeighted(layer, 0.2, out, 0.8, 0, dst=out)
        for zone in zones:
            pts = zone_pts(zone)
            cv2.polylines(out, [pts], True, ZONE_COLOR, thick)
            texts.append(
                (
                    (
                        min(max(0, int(pts[:, 0].min())), w - 40),
                        min(max(0, int(pts[:, 1].min()) - int(22 * scale)), h - 30),
                    ),
                    f"Зона {zone.zone_id}: {zone.name}",
                    ZONE_COLOR,
                    int(16 * scale),
                )
            )

        for ov in overlays:
            color = STATUS_COLORS.get(ov.status, STATUS_COLORS[None])
            x1, y1, x2, y2 = (int(v) for v in ov.track.bbox)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
            if self.draw_history and len(ov.track.history) > 1:
                pts = np.array(
                    [(int(px), int(py)) for _, px, py in ov.track.history], dtype=np.int32
                )
                cv2.polylines(out, [pts], False, color, max(1, thick - 1))
            bx, by = ov.track.bottom_center
            cv2.circle(out, (int(bx), int(by)), thick + 2, color, -1)
            lines = [ov.label]
            if ov.dwell_s > 0:
                lines.append(f"в зоне {ov.dwell_s:.1f} с")
            fs = int(15 * scale)
            for i, line in enumerate(lines):
                texts.append(((x1, max(0, y1 - (len(lines) - i) * (fs + 4) - 2)), line, color, fs))

        if fps is not None or header:
            texts.append(
                (
                    (10, 8),
                    f"{header}  FPS: {fps:.1f}" if fps is not None else header,
                    (255, 255, 255),
                    int(18 * scale),
                )
            )
        return self._draw_texts(out, texts)

    @staticmethod
    def _draw_texts(image: np.ndarray, texts) -> np.ndarray:
        if not texts:
            return image
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        for (x, y), text, bgr, size in texts:
            font = _font(size)
            left, top, right, bottom = draw.textbbox((x, y), text, font=font)
            draw.rectangle((left - 3, top - 2, right + 3, bottom + 2), fill=(0, 0, 0))
            draw.text((x, y), text, font=font, fill=(bgr[2], bgr[1], bgr[0]))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# Кодеки записи результата. Все — через OpenCV, без внешней программы ffmpeg:
#   h264_windows — MP4 H.264 встроенным кодировщиком Windows (Media Foundation): ~7 мс на кадр
#                  1280×720; кодировщик и патентная лицензия на него входят в Windows; только Windows;
#   vp8, vp9     — WebM, кодеки без патентных отчислений (libvpx, BSD) во встроенной в OpenCV сборке
#                  FFmpeg (LGPL); работают везде, но медленно: ~150 и ~600 мс на кадр 1280×720;
#   mp4v         — MPEG-4 Part 2: быстро, но браузер такое видео не покажет.
VIDEO_CODECS: dict[str, tuple[str, str, int]] = {
    "h264_windows": ("H264", ".mp4", getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)),
    "vp8": ("VP80", ".webm", cv2.CAP_FFMPEG),
    "vp9": ("VP90", ".webm", cv2.CAP_FFMPEG),
    "mp4v": ("mp4v", ".mp4", cv2.CAP_FFMPEG),
}
FALLBACK_CHAIN = ("h264_windows", "vp8", "mp4v")  # если выбранный кодек недоступен
VIDEO_MIME = {".webm": "video/webm", ".mp4": "video/mp4"}


def video_mime(path: str | Path) -> str:
    return VIDEO_MIME.get(Path(path).suffix.lower(), "application/octet-stream")


class VideoWriter:
    """Запись обработанного видео сразу в формате, который проигрывает браузер.

    Если выбранный кодек недоступен (h264_windows не на Windows), берётся следующий из
    FALLBACK_CHAIN. Фактический путь (расширение .mp4 или .webm) возвращает ``close()``.
    """

    def __init__(self, path: Path, fps: float, size: tuple[int, int], codec: str = "h264_windows"):
        path.parent.mkdir(parents=True, exist_ok=True)
        chain = [codec] + [c for c in FALLBACK_CHAIN if c != codec]
        self._writer = None
        for name in chain:
            if name not in VIDEO_CODECS:
                continue
            fourcc, suffix, api = VIDEO_CODECS[name]
            target = path.with_suffix(suffix)
            # кодировщик Windows не понимает путей с кириллицей — пишем во временный файл
            temp = _ascii_temp(target) if name == "h264_windows" else None
            out = temp or target
            w = cv2.VideoWriter(str(out), api, cv2.VideoWriter_fourcc(*fourcc), fps, size)
            if w.isOpened():
                self._writer, self.path, self.codec, self._temp = w, target, name, temp
                break
            w.release()
            out.unlink(missing_ok=True)
            logger.info("Кодек видео недоступен, пробую следующий", extra={"codec": name})
        if self._writer is None:
            raise RuntimeError(f"Не удалось создать видеофайл {path}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> Path:
        self._writer.release()
        if self._temp is not None:
            shutil.move(str(self._temp), str(self.path))
        return self.path


def _ascii_temp(target: Path) -> Path | None:
    """Путь из одних латинских символов для временного файла, если в target есть другие."""
    if str(target).isascii():
        return None
    name = f"szm_{uuid.uuid4().hex}{target.suffix}"
    for folder in (_short_path(target.parent), tempfile.gettempdir(), os.environ.get("PUBLIC")):
        if folder and str(folder).isascii() and Path(folder).is_dir():
            return Path(folder) / name
    return None


def _short_path(folder: Path) -> str | None:
    """Короткое имя папки Windows (8.3) — обычно без кириллицы."""
    if os.name != "nt":
        return None
    import ctypes

    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(folder), buf, len(buf))
    return buf.value if 0 < n < len(buf) else None
