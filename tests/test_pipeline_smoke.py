"""Интеграционный прогон всего пайплайна (пропускается, если модель RTMDet-tiny не собрана)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from src.core.settings import PROJECT_ROOT

RTMDET = PROJECT_ROOT / "models" / "rtmdet_tiny_coco.onnx"
pytestmark = pytest.mark.skipif(not RTMDET.exists(), reason="нет models/rtmdet_tiny_coco.onnx")


def test_pipeline_end_to_end(tmp_settings, tmp_path, square_zone):
    from src.core.pipeline import Pipeline, PipelineOptions
    from src.storage.database import Database
    from src.zones.zone_manager import ZoneManager

    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    rng = np.random.default_rng(0)
    for _ in range(50):
        writer.write(rng.integers(40, 80, (360, 640, 3), dtype=np.uint8))
    writer.release()

    tmp_settings.detection.model = str(RTMDET)
    tmp_settings.output.transcode_h264 = False
    zm = ZoneManager(tmp_path / "zones.yaml")
    zm.upsert(square_zone)
    opts = PipelineOptions.from_settings(tmp_settings, recognition_enabled=False)
    opts.recognition_enabled = False
    db = Database.from_settings(tmp_settings)
    res = Pipeline(tmp_settings, opts, zone_manager=zm, db=db, output_dir=tmp_path / "out").run(
        str(video)
    )
    assert res.stats["frames_processed"] == 10  # 2 с × 5 кадр/с
    assert res.output_video and (tmp_path / "out").exists()
    with open(res.tracks_path, encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh]
    assert len(rows) == 10 and rows[0]["w"] == 640
    assert res.stats["video"]["width"] == 640
