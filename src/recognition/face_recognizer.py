"""Распознавание лиц: выравнивание, embedding, сравнение с базой сотрудников.

Поддерживаемые модели (единый детектор YuNet для честного сравнения):

* ``arcface``       — InsightFace ArcFace ResNet-50 (w600k_r50.onnx, buffalo_l), ONNX Runtime;
* ``mobilefacenet`` — InsightFace ArcFace MobileFaceNet (w600k_mbf.onnx, buffalo_s);
* ``sface``         — OpenCV SFace (face_recognition_sface_2021dec.onnx);
* ``auraface``      — AuraFace v1 (fal.ai, ResNet100 + ArcFace, Apache-2.0; glintr100.onnx), ONNX Runtime;
* ``intel0095``     — Intel face-reidentification-retail-0095 (MobileNetV2, Apache-2.0), OpenVINO;
* ``dlib``          — face_recognition/dlib ResNet (128-d, евклидово расстояние), если пакет установлен.

Описания моделей для интерфейса и документации — ``src/recognition/face_models_info.py``.

Пакет ``insightface`` не используется напрямую: под Windows/Python 3.13+ он требует сборки
C++-расширений. Те же ONNX-модели запускаются через onnxruntime с эталонным выравниванием.

Типы метрик разделены явно: для косинусного СХОДСТВА больше = лучше и порог — нижняя граница;
для евклидова РАССТОЯНИЯ меньше = лучше и порог — верхняя граница.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from src.core.settings import RecognitionSettings, resolve_path
from src.core.types import FaceDetection, FaceQuality, RecognitionResult, RecognitionStatus
from src.detection.person_detector import ModelLoadError
from src.recognition.face_detector import DOWNLOAD_HINT, FaceDetector, assess_quality

logger = logging.getLogger(__name__)

ScoreType = Literal["cosine_similarity", "euclidean_distance"]

# Эталонные точки ArcFace для кропа 112×112
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Предварительные (НЕ валидированные) пороги — используются, только если калибровки нет.
PROVISIONAL_THRESHOLDS: dict[str, float] = {
    "arcface": 0.35,  # cosine similarity
    "mobilefacenet": 0.35,  # cosine similarity
    "sface": 0.363,  # cosine similarity, значение из документации OpenCV
    "auraface": 0.35,  # cosine similarity, как у ArcFace (та же функция потерь)
    "intel0095": 0.5,  # cosine similarity; авторы порог не публикуют — нужна калибровка
    "dlib": 0.6,  # euclidean distance, значение из документации face_recognition
}

# Эталонные точки Intel face-reidentification-retail-0095 (доли стороны кропа 128×128)
INTEL_REID_DST = np.array(
    [
        [0.31556875, 0.46157411],
        [0.68262292, 0.46157411],
        [0.50026250, 0.64050536],
        [0.34947188, 0.82469196],
        [0.65343646, 0.82469196],
    ],
    dtype=np.float32,
)


def _ordered_landmarks(lm: np.ndarray) -> np.ndarray:
    """Глаза и углы рта упорядочиваются слева направо по изображению."""
    lm = lm.astype(np.float32).copy()
    if lm[0, 0] > lm[1, 0]:
        lm[[0, 1]] = lm[[1, 0]]
    if lm[3, 0] > lm[4, 0]:
        lm[[3, 4]] = lm[[4, 3]]
    return lm


def align_face(
    image: np.ndarray, landmarks: np.ndarray, size: int = 112, dst: np.ndarray | None = None
) -> np.ndarray:
    """Поворот и масштаб лица к эталонным точкам (по умолчанию — ArcFace 112×112)."""
    src = _ordered_landmarks(landmarks)
    dst = ARCFACE_DST * (size / 112.0) if dst is None else dst
    matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if matrix is None:
        raise ValueError("Не удалось выровнять лицо")
    # бикубическая интерполяция: мелкое лицо с камеры (30–50 px) растягивается до 112 px
    # заметно чётче, чем билинейной (по умолчанию)
    return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_CUBIC, borderValue=0.0)


def _l2(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class FaceEmbedder(ABC):
    name: str = ""
    score_type: ScoreType = "cosine_similarity"

    @abstractmethod
    def embed(self, image: np.ndarray, face: FaceDetection) -> np.ndarray: ...

    def compare(self, a: np.ndarray, b: np.ndarray) -> float:
        if self.score_type == "cosine_similarity":
            return float(np.dot(_l2(a), _l2(b)))
        return float(np.linalg.norm(a - b))

    def better(self, a: float, b: float) -> bool:
        return a > b if self.score_type == "cosine_similarity" else a < b


class ArcFaceOnnxEmbedder(FaceEmbedder):
    score_type: ScoreType = "cosine_similarity"

    def __init__(self, model_path: str, name: str = "arcface"):
        self.name = name
        path = resolve_path(model_path)
        if path is None or not path.exists():
            raise ModelLoadError(f"Модель {name} не найдена: {path}. {DOWNLOAD_HINT}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelLoadError("Не установлен onnxruntime") from exc
        providers = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()
        ]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, image, face):
        aligned = align_face(image, face.landmarks)
        blob = cv2.dnn.blobFromImage(
            aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        out = self.session.run(None, {self.input_name: blob})[0]
        return _l2(out)


class SFaceEmbedder(FaceEmbedder):
    name = "sface"
    score_type: ScoreType = "cosine_similarity"

    def __init__(self, model_path: str):
        path = resolve_path(model_path)
        if path is None or not path.exists():
            raise ModelLoadError(f"Модель SFace не найдена: {path}. {DOWNLOAD_HINT}")
        self.model = cv2.FaceRecognizerSF.create(str(path), "")

    def embed(self, image, face):
        raw = face.raw
        if raw is None:
            x1, y1, x2, y2 = face.bbox
            raw = np.concatenate(
                [[x1, y1, x2 - x1, y2 - y1], face.landmarks.ravel(), [face.score]]
            ).astype(np.float32)
        aligned = self.model.alignCrop(image, raw)
        return _l2(self.model.feature(aligned))


class IntelReidEmbedder(FaceEmbedder):
    """Intel face-reidentification-retail-0095 (Open Model Zoo, Apache-2.0) через OpenVINO.

    Вход 1×3×128×128 BGR без нормализации (вычитание среднего и масштаб встроены в модель),
    лицо выравнивается к эталонным точкам авторов; выход — вектор из 256 чисел, сравнение
    по косинусу."""

    name = "intel0095"
    score_type: ScoreType = "cosine_similarity"
    SIZE = 128

    def __init__(self, model_path: str):
        path = resolve_path(model_path)
        if path is None or not path.exists():
            raise ModelLoadError(f"Модель Intel 0095 не найдена: {path}. {DOWNLOAD_HINT}")
        try:
            import openvino as ov
        except ImportError as exc:
            raise ModelLoadError(
                "Не установлен пакет openvino (нужен модели Intel 0095): pip install -e .[intel]"
            ) from exc
        self.model = ov.Core().compile_model(str(path), "CPU")
        self._dst = INTEL_REID_DST * self.SIZE

    def embed(self, image, face):
        aligned = align_face(image, face.landmarks, self.SIZE, self._dst)
        blob = aligned.transpose(2, 0, 1)[None].astype(np.float32)  # BGR, 0–255
        out = self.model(blob)[self.model.output(0)]
        return _l2(np.asarray(out))


class DlibEmbedder(FaceEmbedder):
    name = "dlib"
    score_type: ScoreType = "euclidean_distance"

    def __init__(self) -> None:
        try:
            import face_recognition  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ModelLoadError(
                "face_recognition/dlib не установлен (требует C++-компилятор и CMake): pip install face_recognition"
            ) from exc
        self._fr = face_recognition

    def embed(self, image, face):
        x1, y1, x2, y2 = (int(v) for v in face.bbox)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        enc = self._fr.face_encodings(rgb, known_face_locations=[(y1, x2, y2, x1)], num_jitters=1)
        if not enc:
            raise ValueError("dlib не вычислил дескриптор")
        return np.asarray(enc[0], dtype=np.float32)


FACE_MODELS = ("sface", "auraface", "intel0095", "arcface", "mobilefacenet", "dlib")
DEFAULT_MODEL_PATHS = {
    "arcface": "models/w600k_r50.onnx",
    "mobilefacenet": "models/w600k_mbf.onnx",
    "sface": "models/face_recognition_sface_2021dec.onnx",
    "auraface": "models/auraface/glintr100.onnx",
    "intel0095": "models/intel/face-reidentification-retail-0095.xml",
}


def model_path(name: str, settings: RecognitionSettings) -> str | None:
    """Путь к файлу модели: из настроек, иначе стандартный."""
    cfg = settings.models.get(name)
    return (cfg.path if cfg and cfg.path else None) or DEFAULT_MODEL_PATHS.get(name)


def create_embedder(name: str, settings: RecognitionSettings) -> FaceEmbedder:
    path = model_path(name, settings)
    if name in ("arcface", "mobilefacenet", "auraface"):
        # AuraFace — та же архитектура и предобработка, что у ArcFace InsightFace (112×112, RGB)
        return ArcFaceOnnxEmbedder(path, name)  # type: ignore[arg-type]
    if name == "sface":
        return SFaceEmbedder(path)  # type: ignore[arg-type]
    if name == "intel0095":
        return IntelReidEmbedder(path)  # type: ignore[arg-type]
    if name == "dlib":
        return DlibEmbedder()
    raise ValueError(f"Неизвестная модель распознавания: {name}")


@dataclass
class ThresholdInfo:
    value: float
    score_type: ScoreType
    source: Literal["config", "calibrated", "provisional"]


def resolve_threshold(
    name: str, embedder: FaceEmbedder, settings: RecognitionSettings
) -> ThresholdInfo:
    cfg = settings.models.get(name)
    if cfg and cfg.threshold is not None:
        return ThresholdInfo(float(cfg.threshold), embedder.score_type, "config")
    path = resolve_path(settings.thresholds_file)
    if path and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            entry = data.get("thresholds", data).get(name)
            if entry and entry.get("score_type") == embedder.score_type:
                return ThresholdInfo(float(entry["threshold"]), embedder.score_type, "calibrated")
        except (ValueError, AttributeError, KeyError) as exc:
            logger.warning("Файл калибровки порогов повреждён", extra={"error": str(exc)})
    logger.warning(
        "Используется ПРЕДВАРИТЕЛЬНЫЙ порог распознавания; откалибруйте его benchmarks/compare_faces.py",
        extra={"model": name, "threshold": PROVISIONAL_THRESHOLDS[name]},
    )
    return ThresholdInfo(PROVISIONAL_THRESHOLDS[name], embedder.score_type, "provisional")


@dataclass
class GalleryEntry:
    employee_id: int
    name: str
    templates: np.ndarray  # (k, d)


@dataclass
class MatchDetails:
    candidates: list[tuple[int, float]] = field(
        default_factory=list
    )  # (employee_id, score), лучший первым
    embed_ms: float = 0.0


class FaceRecognizer:
    """Детекция → качество → выравнивание → embedding → сравнение → решение."""

    _lock = threading.RLock()  # запасной (у объектов без __init__ в тестах); свой — в __init__

    def __init__(
        self,
        settings: RecognitionSettings,
        model: str | None = None,
        detector: FaceDetector | None = None,
    ):
        self.settings = settings
        self.model_name = model or settings.model
        self.detector = detector or FaceDetector(
            settings.face_detector_model, settings.face_detector_confidence
        )
        self.embedder = create_embedder(self.model_name, settings)
        self.threshold = resolve_threshold(self.model_name, self.embedder, settings)
        self.gallery: list[GalleryEntry] = []
        # распознаватель общий для одновременных обработок камер (AppContext.recognizer);
        # детектор лиц OpenCV не потокобезопасен — вызовы моделей по очереди
        self._lock = threading.RLock()

    # ---------- галерея ----------
    def set_gallery(self, entries: list[GalleryEntry]) -> None:
        self.gallery = [e for e in entries if len(e.templates)]

    # ---------- извлечение ----------
    def find_face(self, image: np.ndarray, person_bbox) -> tuple[FaceDetection, FaceQuality] | None:
        with self._lock:
            face = self.detector.detect_in_person(image, person_bbox)
        if face is None:
            return None
        return face, assess_quality(image, face, self.settings)

    def embed(self, image: np.ndarray, face: FaceDetection) -> np.ndarray:
        with self._lock:
            return self.embedder.embed(image, face)

    def enroll_image(self, image: np.ndarray) -> tuple[np.ndarray, FaceQuality]:
        """Шаблон для регистрации: наибольшее лицо на фото, качество обязательно."""
        emb, quality, _ = self.enroll_face(image)
        return emb, quality

    def enroll_face(self, image: np.ndarray) -> tuple[np.ndarray, FaceQuality, FaceDetection]:
        """То же, что enroll_image, плюс найденное лицо (рамка — для миниатюры)."""
        with self._lock:
            faces = self.detector.detect(image)
            if not faces:  # мелкое лицо (например, кадр с камеры) — ищем на увеличенном фото
                h, w = image.shape[:2]
                faces = self.detector.detect(image, upscale_to=min(2 * max(h, w), 2560))
        if not faces:
            raise ValueError("На фотографии не найдено лицо")
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        quality = assess_quality(image, face, self.settings)
        if not quality.acceptable:
            raise ValueError(f"Недостаточное качество фото: {quality.reason}")
        return self.embed(image, face), quality, face

    # ---------- сопоставление ----------
    def match(self, embedding: np.ndarray) -> list[tuple[int, float]]:
        scored = []
        for entry in self.gallery:
            scores = [self.embedder.compare(embedding, t) for t in entry.templates]
            best = max(scores) if self.embedder.score_type == "cosine_similarity" else min(scores)
            scored.append((entry.employee_id, best))
        reverse = self.embedder.score_type == "cosine_similarity"
        return sorted(scored, key=lambda x: x[1], reverse=reverse)

    def decide(
        self, candidates: list[tuple[int, float]]
    ) -> tuple[RecognitionStatus, int | None, float | None, str]:
        thr = self.threshold.value
        band = self.settings.uncertainty_band
        margin = self.settings.match_margin
        if not candidates:
            return RecognitionStatus.UNKNOWN, None, None, "empty_gallery"
        best_id, best = candidates[0]
        second = candidates[1][1] if len(candidates) > 1 else None
        if self.embedder.score_type == "cosine_similarity":
            passes = best >= thr
            clearly_out = best < thr - band
            gap_ok = second is None or (best - second) >= margin
            confidence = best
        else:
            passes = best <= thr
            clearly_out = best > thr + band
            gap_ok = second is None or (second - best) >= margin
            confidence = max(0.0, 1.0 - best)
        if passes and gap_ok:
            return RecognitionStatus.RECOGNIZED, best_id, confidence, "match"
        if passes:
            return RecognitionStatus.UNCERTAIN, None, confidence, "ambiguous_candidates"
        if clearly_out:
            return RecognitionStatus.UNKNOWN, None, confidence, "not_in_gallery"
        return RecognitionStatus.UNCERTAIN, None, confidence, "below_threshold_band"

    def recognize(
        self,
        image: np.ndarray,
        face: FaceDetection,
        quality: FaceQuality,
        track_id: int,
        t: float = 0.0,
    ) -> tuple[RecognitionResult, MatchDetails]:
        details = MatchDetails()
        if not quality.acceptable:
            return (
                RecognitionResult(
                    track_id,
                    RecognitionStatus.UNCERTAIN,
                    model=self.model_name,
                    reason=quality.reason,
                    quality=quality.score,
                    timestamp_s=t,
                ),
                details,
            )
        t0 = time.perf_counter()
        try:
            emb = self.embed(image, face)
        except (ValueError, cv2.error) as exc:
            return (
                RecognitionResult(
                    track_id,
                    RecognitionStatus.UNCERTAIN,
                    model=self.model_name,
                    reason=f"embedding_failed: {exc}",
                    quality=quality.score,
                    timestamp_s=t,
                ),
                details,
            )
        details.embed_ms = (time.perf_counter() - t0) * 1000
        candidates = self.match(emb)
        details.candidates = candidates[:3]
        status, emp_id, conf, reason = self.decide(candidates)
        name = next((e.name for e in self.gallery if e.employee_id == emp_id), None)
        return (
            RecognitionResult(
                track_id, status, emp_id, name, conf, self.model_name, reason, quality.score, t
            ),
            details,
        )
