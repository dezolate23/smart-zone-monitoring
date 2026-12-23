"""Компенсация движения камеры для трекера (GMC, как в статье BoT-SORT).

Между соседними обработанными кадрами ищется аффинное преобразование фона: углы
(``goodFeaturesToTrack``) сопровождаются оптическим потоком Лукаса — Канаде, по парам точек
RANSAC оценивает сдвиг, поворот и масштаб. Трекер переносит прогнозы треков этим
преобразованием, поэтому при повороте или дрожании камеры номера людей не перескакивают.

Методы: ``sparseOptFlow`` (по умолчанию), ``none`` — без компенсации. Только OpenCV (Apache-2.0).
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

METHODS = ("sparseOptFlow", "none")


class CameraMotion:
    def __init__(self, method: str = "sparseOptFlow", downscale: int = 2):
        if method not in METHODS:
            logger.warning(
                "Метод компенсации движения камеры не поддерживается, используется sparseOptFlow",
                extra={"method": method},
            )
            method = "sparseOptFlow"
        self.method = method
        self.downscale = max(1, int(downscale))
        self._prev: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None

    def reset(self) -> None:
        self._prev = None
        self._prev_pts = None

    def estimate(self, image: np.ndarray | None) -> np.ndarray:
        """Матрица 2×3: точка предыдущего кадра → точка текущего (в пикселях исходного кадра)."""
        eye = np.eye(2, 3)
        if self.method == "none" or image is None or image.size == 0:
            return eye
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if self.downscale > 1:
            h, w = gray.shape[:2]
            gray = cv2.resize(gray, (w // self.downscale, h // self.downscale))
        pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=1000, qualityLevel=0.01, minDistance=1, blockSize=3
        )
        prev, prev_pts = self._prev, self._prev_pts
        self._prev, self._prev_pts = gray, pts
        if prev is None or prev_pts is None or len(prev_pts) < 5 or prev.shape != gray.shape:
            return eye
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, prev_pts, None)
        if nxt is None:
            return eye
        good = status.reshape(-1).astype(bool)
        if good.sum() < 5:
            return eye
        m, _ = cv2.estimateAffinePartial2D(prev_pts[good], nxt[good], method=cv2.RANSAC)
        if m is None:
            return eye
        m = m.astype(np.float64)
        m[:, 2] *= self.downscale  # сдвиг — в пиксели исходного кадра
        return m
