"""Мелкие лица с камеры: увеличение области головы перед поиском и порог размера."""

from __future__ import annotations

import numpy as np

from src.core.settings import RecognitionSettings
from src.core.types import FaceDetection
from src.recognition.face_detector import FaceDetector, assess_quality


class _StubYuNet:
    """Вместо YuNet: запоминает размер входа и возвращает лицо в центре увеличенной области."""

    def __init__(self):
        self.input_size = None

    def setInputSize(self, size):  # noqa: N802 — имя как у OpenCV
        self.input_size = size

    def detect(self, crop):
        h, w = crop.shape[:2]
        fw = w / 4
        x, y = w / 2 - fw / 2, h / 4
        lm = [x + fw * 0.3, y + fw * 0.4, x + fw * 0.7, y + fw * 0.4, x + fw / 2, y + fw * 0.6]
        lm += [x + fw * 0.35, y + fw * 0.8, x + fw * 0.65, y + fw * 0.8]
        return None, np.array([[x, y, fw, fw, *lm, 0.9]], dtype=np.float32)


def _detector() -> FaceDetector:
    det = FaceDetector.__new__(FaceDetector)
    det._det = _StubYuNet()
    det.score_threshold = 0.7
    return det


def test_small_head_region_is_upscaled_and_mapped_back():
    det = _detector()
    image = np.zeros((720, 1280, 3), np.uint8)
    roi = (600.0, 300.0, 680.0, 400.0)  # голова 80×100 px — далеко от камеры
    face = det.detect(image, roi, upscale_to=360)[0]
    assert max(det._det.input_size) >= 359  # область увеличена перед поиском
    x1, y1, x2, y2 = face.bbox
    assert 600 <= x1 < x2 <= 680 and 300 <= y1 < y2 <= 400  # координаты — в исходном кадре
    assert abs((x2 - x1) - 20) < 1.0  # ширина лица — четверть области, как в исходном масштабе
    assert np.all((face.landmarks[:, 0] >= 600) & (face.landmarks[:, 0] <= 680))


def test_large_region_not_upscaled():
    det = _detector()
    image = np.zeros((720, 1280, 3), np.uint8)
    det.detect(image, (0.0, 0.0, 800.0, 600.0), upscale_to=360)
    assert det._det.input_size == (800, 600)


def test_face_of_30px_from_camera_is_acceptable_by_default():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)  # резкая текстура
    lm = np.array([[90, 95], [110, 95], [100, 103], [92, 112], [108, 112]], np.float32)
    face = FaceDetection(bbox=(85.0, 85.0, 115.0, 117.0), score=0.85, landmarks=lm)
    q = assess_quality(image, face, RecognitionSettings())
    assert q.acceptable, q.reason
    tiny = FaceDetection(bbox=(85.0, 85.0, 105.0, 105.0), score=0.85, landmarks=lm)
    assert assess_quality(image, tiny, RecognitionSettings()).reason == "face_too_small"
