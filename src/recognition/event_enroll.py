"""Шаблон лица из видео события: лица человека на кадрах вокруг момента события.

Используется в карточке события журнала: «система не узнала — вот лица из этого видео, отметьте
нужные и постройте шаблон сотрудника». Берутся исходные кадры видео (без разметки), а не
сохранённый кадр события, на котором нарисованы рамки и подписи."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FaceCandidate:
    t: float  # секунда видео
    image: np.ndarray  # лицо с полями, RGB — для показа
    embedding: np.ndarray  # шаблон (вектор) выбранной модели
    quality: float  # итоговая оценка качества 0..1
    size_px: float  # меньшая сторона лица на кадре


def face_thumb(frame: np.ndarray, bbox, size: int = 160) -> np.ndarray:
    """Лицо с полями 40 %, квадрат size×size, RGB (кадр — BGR)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    pad = 0.4 * max(x2 - x1, y2 - y1)
    cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    cx2, cy2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
    crop = frame[cy1:cy2, cx1:cx2]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def thumb_jpeg(rgb: np.ndarray, size: int = 128) -> bytes:
    """Миниатюра лица для хранения: JPEG size×size (вход — RGB, как у face_thumb)."""
    small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    if not ok:
        raise ValueError("Не удалось сохранить миниатюру лица")
    return buf.tobytes()


def sample_times(center_s: float, duration_s: float, window_s: float, step_s: float) -> list[float]:
    """Моменты видео вокруг события: сначала само событие, затем всё дальше от него."""
    times = {round(center_s, 3)}
    k = 1
    while k * step_s <= window_s:
        for t in (center_s - k * step_s, center_s + k * step_s):
            if 0 <= t <= max(0.0, duration_s - 0.05):
                times.add(round(t, 3))
        k += 1
    return sorted(times, key=lambda t: (abs(t - center_s), t))


def faces_from_video(
    source: str | Path,
    center_s: float,
    person_detector,
    recognizer,
    window_s: float = 4.0,
    step_s: float = 0.5,
    max_candidates: int = 8,
) -> list[FaceCandidate]:
    """Годные лица людей на кадрах видео в пределах ±window_s секунд от события.

    person_detector — PersonDetector (рамки людей), recognizer — FaceRecognizer: поиск лица в
    области головы (с увеличением мелкой области), оценка качества, шаблон. Лица плохого качества
    не берутся. Возвращаются лучшие по качеству, не больше max_candidates."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео: {source}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = frames / fps if frames else center_s + window_s
        found: list[FaceCandidate] = []
        for t in sample_times(center_s, duration, window_s, step_s):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            for det in person_detector.detect(frame):
                hit = recognizer.find_face(frame, det.bbox)
                if hit is None:
                    continue
                face, quality = hit
                if not quality.acceptable:
                    continue
                try:
                    emb = recognizer.embed(frame, face)
                except ValueError:  # лицо не выровнялось
                    continue
                found.append(
                    FaceCandidate(
                        t, face_thumb(frame, face.bbox), emb, quality.score, quality.size_px
                    )
                )
    finally:
        cap.release()
    found.sort(key=lambda c: -c.quality)
    return found[:max_candidates]
