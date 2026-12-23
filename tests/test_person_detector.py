"""Детектор людей RTMDet-tiny: подготовка кадра, разбор выходов сети, запуск модели ONNX."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.settings import PROJECT_ROOT, DetectionSettings
from src.detection.person_detector import (
    PAD_VALUE,
    ModelLoadError,
    PersonDetector,
    letterbox,
    postprocess,
)

RTMDET = PROJECT_ROOT / "models" / "rtmdet_tiny_coco.onnx"


def test_letterbox_keeps_aspect_and_pads_bottom_right():
    image = np.full((360, 1280, 3), 7, np.uint8)
    canvas, scale = letterbox(image, 640)
    assert canvas.shape == (640, 640, 3)
    assert scale == pytest.approx(0.5)
    assert (canvas[:180] == 7).all()  # кадр в левом верхнем углу
    assert (canvas[180:] == PAD_VALUE).all()  # снизу — серое поле


def test_postprocess_scales_filters_and_suppresses():
    boxes = np.array(
        [
            [10, 10, 60, 110],  # человек
            [12, 11, 61, 112],  # дубль той же рамки — уберёт NMS
            [300, 50, 340, 150],  # второй человек
            [400, 400, 450, 500],  # низкая уверенность
            [600, 300, 700, 400],  # выходит за край кадра после масштаба → обрезается
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.6, 0.2, 0.7], dtype=np.float32)
    dets = postprocess(boxes, scores, 0.5, (720, 1280, 3), confidence=0.35, iou_threshold=0.65)
    assert [round(d.confidence, 1) for d in dets] == [0.9, 0.7, 0.6]
    assert dets[0].bbox == pytest.approx((20, 20, 120, 220))
    assert dets[1].bbox == pytest.approx((1200, 600, 1280, 720))
    assert all(d.class_id == 0 for d in dets)


def test_postprocess_empty():
    boxes = np.zeros((5, 4), np.float32)
    scores = np.full(5, 0.1, np.float32)
    assert postprocess(boxes, scores, 1.0, (640, 640, 3), 0.35, 0.65) == []


def test_missing_onnx_gives_hint(tmp_path):
    settings = DetectionSettings(model=str(tmp_path / "нет.onnx"))
    with pytest.raises(ModelLoadError, match="download_models.py --only rtmdet"):
        PersonDetector(settings)


@pytest.mark.skipif(not RTMDET.exists(), reason="нет models/rtmdet_tiny_coco.onnx")
def test_rtmdet_onnx_runs_on_frame():
    detector = PersonDetector(DetectionSettings(model=str(RTMDET), device="cpu"))
    assert detector.device == "cpu"
    frame = np.random.default_rng(0).integers(40, 80, (360, 640, 3), dtype=np.uint8)
    dets = detector.detect(frame)
    assert isinstance(dets, list)  # на шуме людей быть не должно, но формат проверяется
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 360
