"""Детекция людей: RTMDet-tiny (ONNX, Apache-2.0) или модель Ultralytics YOLO (.pt).

Основной детектор — RTMDet-tiny (OpenMMLab), файл ``models/rtmdet_tiny_coco.onnx``, запускается
через onnxruntime. Модель позы YOLO11n-pose (метод «щиколотки») по-прежнему загружается через
Ultralytics: какой движок использовать, определяется по расширению файла модели.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from src.core.settings import DetectionSettings, resolve_path
from src.core.types import Detection

logger = logging.getLogger(__name__)

PERSON_CLASS_ID = 0
PAD_VALUE = 114  # заливка поля вокруг кадра, как при обучении RTMDet


class ModelLoadError(RuntimeError):
    """Модель не найдена или не загружается."""


def select_device(requested: str = "auto") -> str:
    """auto → cuda, если PyTorch видит совместимый GPU, иначе cpu (CPU fallback)."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            # современные сборки PyTorch не поддерживают GPU ниже sm_50
            if major >= 5:
                return "cuda:0"
            logger.warning("GPU слишком старый для текущей сборки PyTorch, используется CPU")
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Кадр уменьшается (или увеличивается) с сохранением пропорций и вписывается в левый
    верхний угол квадрата size×size; остаток заливается серым 114. Возвращает (вход, масштаб)."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    canvas = np.full((size, size, 3), PAD_VALUE, np.uint8)
    canvas[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, scale


def postprocess(
    boxes: np.ndarray,
    scores: np.ndarray,
    scale: float,
    image_shape: tuple[int, ...],
    confidence: float,
    iou_threshold: float,
) -> list[Detection]:
    """Выходы сети (рамки во входе size×size и уверенность «человек») → детекции на кадре:
    порог уверенности, перевод в координаты кадра, NMS, обрезка по границам кадра."""
    keep = scores >= confidence
    boxes, scores = boxes[keep] / scale, scores[keep]
    if len(boxes) == 0:
        return []
    h, w = image_shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
    idx = np.array(
        cv2.dnn.NMSBoxes(xywh, scores.tolist(), confidence, iou_threshold), dtype=int
    ).reshape(-1)
    order = idx[np.argsort(-scores[idx])]
    return [
        Detection(
            bbox=tuple(float(v) for v in boxes[i]),  # type: ignore[arg-type]
            confidence=float(scores[i]),
            class_id=PERSON_CLASS_ID,
        )
        for i in order
        if boxes[i][2] > boxes[i][0] and boxes[i][3] > boxes[i][1]
    ]


class _RTMDet:
    """RTMDet-tiny в ONNX: вход image (1, 3, S, S) BGR 0–255, выходы boxes и scores."""

    def __init__(self, weights: Path, device: str):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - зависит от окружения
            raise ModelLoadError("Не установлен onnxruntime") from exc
        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(weights), providers=providers)
        self.device = "cuda:0" if providers[0].startswith("CUDA") else "cpu"
        self.input_name = self.session.get_inputs()[0].name
        self.size = int(self.session.get_inputs()[0].shape[2])

    def __call__(self, image: np.ndarray, settings: DetectionSettings) -> list[Detection]:
        x, scale = letterbox(image, self.size)
        boxes, scores = self.session.run(
            None, {self.input_name: x.transpose(2, 0, 1)[None].astype(np.float32)}
        )
        return postprocess(
            boxes[0], scores[0], scale, image.shape, settings.confidence, settings.iou_threshold
        )


class PersonDetector:
    _lock = threading.Lock()  # запасной (объекты без __init__ в тестах); свой — в __init__

    def __init__(self, settings: DetectionSettings, use_pose: bool = False):
        self.settings = settings
        self.use_pose = use_pose
        self._lock = threading.Lock()
        model_name = settings.pose_model if use_pose else settings.model
        weights = resolve_path(model_name)
        assert weights is not None
        self.model_name = Path(model_name).name
        self._rtmdet: _RTMDet | None = None
        if weights.suffix.lower() == ".onnx":
            if not weights.exists():
                raise ModelLoadError(
                    f"Нет файла модели детекции {model_name}. Выполните в папке системы: "
                    "python scripts/download_models.py --only rtmdet"
                )
            try:
                self._rtmdet = _RTMDet(weights, select_device(settings.device))
            except Exception as exc:
                raise ModelLoadError(f"Не удалось загрузить модель {model_name}: {exc}") from exc
            self.device = self._rtmdet.device
        else:
            self.device = select_device(settings.device)
            self.model = self._load_ultralytics(weights, model_name)
        logger.info(
            "Детектор загружен",
            extra={"model": self.model_name, "device": self.device, "pose": use_pose},
        )

    @staticmethod
    def _load_ultralytics(weights: Path, model_name: str):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - зависит от окружения
            raise ModelLoadError(
                "Метод «щиколотки» и модели .pt требуют пакет ultralytics (AGPL-3.0), он не установлен: "
                "pip install -e .[pose]"
            ) from exc
        try:
            if weights.exists():
                return YOLO(str(weights))
            # Ultralytics скачивает официальные веса по имени файла
            logger.info("Веса не найдены локально, загрузка", extra={"model": weights.name})
            model = YOLO(weights.name)
            downloaded = Path(getattr(model, "ckpt_path", "") or weights.name)
            if downloaded.exists() and downloaded.resolve() != weights.resolve():
                weights.parent.mkdir(parents=True, exist_ok=True)
                downloaded.replace(weights)
            return model
        except Exception as exc:
            raise ModelLoadError(
                f"Не удалось загрузить модель детекции {model_name}: {exc}"
            ) from exc

    def detect(self, image: np.ndarray) -> list[Detection]:
        # один детектор на все обработки (кэш get_detector), а камеры на странице «Анализ видео»
        # обрабатываются одновременно — вызовы идут по очереди
        if self._rtmdet is not None:
            with self._lock:
                return self._rtmdet(image, self.settings)
        with self._lock:
            s = self.settings
            results = self.model.predict(
                image,
                conf=s.pose_confidence if self.use_pose else s.confidence,
                iou=s.pose_iou_threshold if self.use_pose else s.iou_threshold,
                imgsz=self.settings.imgsz,
                classes=[PERSON_CLASS_ID],
                device=self.device,
                verbose=False,
            )
        if not results:
            return []
        res = results[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        kps = None
        if (
            self.use_pose
            and getattr(res, "keypoints", None) is not None
            and res.keypoints.data is not None
        ):
            kps = res.keypoints.data.cpu().numpy()  # (N, 17, 3)
        detections = []
        for i in range(len(xyxy)):
            detections.append(
                Detection(
                    bbox=tuple(float(v) for v in xyxy[i]),  # type: ignore[arg-type]
                    confidence=float(conf[i]),
                    class_id=int(cls[i]),
                    keypoints=kps[i] if kps is not None and i < len(kps) else None,
                )
            )
        return detections
