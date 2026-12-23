"""Детекция лиц (OpenCV YuNet) и оценка качества лица."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from src.core.settings import RecognitionSettings, resolve_path
from src.core.types import BBox, FaceDetection, FaceQuality
from src.detection.person_detector import ModelLoadError

logger = logging.getLogger(__name__)

DOWNLOAD_HINT = "Запустите: python scripts/download_models.py"
# область головы человека меньше этого размера увеличивается перед поиском лица
HEAD_ROI_TARGET = 360
MAX_UPSCALE = 4.0


class FaceDetector:
    """YuNet: быстрый детектор лиц с 5 ключевыми точками (нужны для выравнивания)."""

    def __init__(self, model_path: str, score_threshold: float = 0.7, nms_threshold: float = 0.3):
        path = resolve_path(model_path)
        if path is None or not path.exists():
            raise ModelLoadError(f"Модель детектора лиц не найдена: {path}. {DOWNLOAD_HINT}")
        try:
            self._det = cv2.FaceDetectorYN.create(
                str(path), "", (320, 320), score_threshold, nms_threshold, 5000
            )
        except cv2.error as exc:
            raise ModelLoadError(f"Не удалось загрузить YuNet: {exc}") from exc
        self.score_threshold = score_threshold

    def detect(
        self, image: np.ndarray, roi: BBox | None = None, upscale_to: int = 0
    ) -> list[FaceDetection]:
        """Лица на кадре или в его области roi.

        upscale_to > 0: если область меньше этого размера (по большей стороне), она увеличивается
        (не более чем в MAX_UPSCALE раз) перед поиском. YuNet плохо находит лица меньше ~30 px —
        на видео с камеры, висящей далеко, лицо в 30–50 px так находится уверенно. Координаты
        лица и ключевых точек возвращаются в масштабе исходного кадра."""
        h, w = image.shape[:2]
        ox, oy = 0, 0
        crop = image
        if roi is not None:
            x1, y1, x2, y2 = roi
            ox, oy = max(0, int(x1)), max(0, int(y1))
            ex, ey = min(w, int(x2)), min(h, int(y2))
            if ex - ox < 16 or ey - oy < 16:
                return []
            crop = image[oy:ey, ox:ex]
        ch, cw = crop.shape[:2]
        scale = 1.0
        if upscale_to and max(ch, cw) < upscale_to:
            scale = min(MAX_UPSCALE, upscale_to / max(ch, cw))
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            ch, cw = crop.shape[:2]
        self._det.setInputSize((cw, ch))
        _, faces = self._det.detect(crop)
        if faces is None:
            return []
        result = []
        for row in faces:
            row = row.copy()
            row[:14] /= scale  # обратно в масштаб области
            row[0] += ox
            row[1] += oy
            row[4:14:2] += ox
            row[5:14:2] += oy
            x, y, fw, fh = (float(v) for v in row[:4])
            result.append(
                FaceDetection(
                    bbox=(x, y, x + fw, y + fh),
                    score=float(row[14]),
                    landmarks=row[4:14].reshape(5, 2).astype(np.float32),
                    raw=row.astype(np.float32),
                )
            )
        return result

    def detect_in_person(self, image: np.ndarray, person_bbox: BBox) -> FaceDetection | None:
        """Наибольшее лицо в верхней части рамки человека."""
        x1, y1, x2, y2 = person_bbox
        bw, bh = x2 - x1, y2 - y1
        roi = (x1 - 0.1 * bw, y1 - 0.05 * bh, x2 + 0.1 * bw, y1 + 0.6 * bh)
        faces = self.detect(image, roi, upscale_to=HEAD_ROI_TARGET)
        if not faces:
            return None
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def assess_quality(image: np.ndarray, face: FaceDetection, s: RecognitionSettings) -> FaceQuality:
    x1, y1, x2, y2 = (int(round(v)) for v in face.bbox)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    size = float(min(x2 - x1, y2 - y1))
    if size <= 4:
        return FaceQuality(size, 0.0, 1.0, face.score, 0.0, False, "face_too_small")
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (112, 112))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    lm = face.landmarks
    eyes = lm[:2]
    eye_dist = float(np.linalg.norm(eyes[0] - eyes[1])) or 1.0
    yaw_ratio = abs(float(lm[2][0] - eyes[:, 0].mean())) / eye_dist

    s_size = min(1.0, size / (2.0 * s.min_face_size))
    s_sharp = min(1.0, sharpness / (3.0 * s.min_sharpness))
    s_pose = max(0.0, 1.0 - yaw_ratio / (2.0 * s.max_yaw_ratio))
    score = 0.3 * s_size + 0.25 * s_sharp + 0.25 * s_pose + 0.2 * face.score

    reason = ""
    if size < s.min_face_size:
        reason = "face_too_small"
    elif sharpness < s.min_sharpness:
        reason = "face_blurry"
    elif yaw_ratio > s.max_yaw_ratio:
        reason = "face_not_frontal"
    elif face.score < s.face_detector_confidence:
        reason = "low_detector_confidence"
    return FaceQuality(size, sharpness, yaw_ratio, face.score, float(score), reason == "", reason)
