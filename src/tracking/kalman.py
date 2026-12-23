"""Фильтр Калмана для рамки человека: модель постоянной скорости.

Состояние — 4 координаты рамки и их скорости (8 чисел). Два варианта координат:
  * ``xyah`` — центр, отношение ширины к высоте, высота (как в статье ByteTrack);
  * ``xywh`` — центр, ширина, высота (как в статье BoT-SORT: ширина рамки следится точнее).
Шум процесса и измерения пропорционален размеру рамки: у дальних (маленьких) людей
допустимые смещения меньше, у ближних — больше.

Реализация написана по стандартным формулам фильтра Калмана (лицензия проекта).
"""

from __future__ import annotations

import numpy as np

STD_POSITION = 1.0 / 20  # шум положения — доля размера рамки
STD_VELOCITY = 1.0 / 160  # шум скорости — доля размера рамки


class KalmanBoxFilter:
    """Матрицы общие для всех треков; состояние (mean, cov) хранит сам трек."""

    def __init__(self, layout: str = "xyah"):
        if layout not in ("xyah", "xywh"):
            raise ValueError(f"Неизвестный вид координат: {layout}")
        self.layout = layout
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)  # x' = x + v (шаг — один обработанный кадр)
        self.H = np.eye(4, 8)

    # ------------------------------------------------------------------ шумы
    def _scale(self, mean: np.ndarray) -> np.ndarray:
        """Размер, к которому привязан шум каждой из 4 координат."""
        if self.layout == "xyah":
            h = mean[3]
            return np.array([h, h, np.nan, h])
        w, h = mean[2], mean[3]
        return np.array([w, h, w, h])

    def _std(self, mean: np.ndarray, k: float, aspect: float) -> np.ndarray:
        s = k * self._scale(mean)
        if self.layout == "xyah":
            s[2] = aspect  # отношение сторон почти не меняется
        return s

    # ------------------------------------------------------------------ шаги
    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.concatenate([z, np.zeros(4)])
        std = np.concatenate(
            [self._std(mean, 2 * STD_POSITION, 1e-2), self._std(mean, 10 * STD_VELOCITY, 1e-5)]
        )
        return mean, np.diag(std**2)

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        std = np.concatenate(
            [self._std(mean, STD_POSITION, 1e-2), self._std(mean, STD_VELOCITY, 1e-5)]
        )
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + np.diag(std**2)
        return mean, cov

    def project(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.diag(self._std(mean, STD_POSITION, 1e-1) ** 2)
        return self.H @ mean, self.H @ cov @ self.H.T + r

    def update(
        self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        zm, s = self.project(mean, cov)
        # K = P Hᵀ S⁻¹; S симметрична и положительно определена — решаем систему, не обращая
        gain = np.linalg.solve(s, (cov @ self.H.T).T).T
        mean = mean + gain @ (z - zm)
        cov = cov - gain @ s @ gain.T
        return mean, cov

    # ------------------------------------------------------------------ координаты
    def to_measurement(self, xyxy: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = (float(v) for v in xyxy)
        w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
        cx, cy = x1 + w / 2, y1 + h / 2
        return np.array([cx, cy, w / h, h] if self.layout == "xyah" else [cx, cy, w, h])

    def to_xyxy(self, mean: np.ndarray) -> np.ndarray:
        cx, cy, a, h = mean[:4]
        w = a * h if self.layout == "xyah" else a
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
