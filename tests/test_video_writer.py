"""Запись обработанного видео без внешнего ffmpeg: H.264 кодировщиком Windows, WebM (VP8/VP9)."""

from __future__ import annotations

import sys

import cv2
import numpy as np
import pytest

from src.core.settings import OutputSettings
from src.visualization.video_visualizer import VideoWriter, video_mime


def _frames(n=6):
    out = []
    for i in range(n):
        f = np.zeros((120, 160, 3), np.uint8)
        cv2.circle(f, (20 + 20 * i, 60), 15, (0, 0, 255), -1)
        out.append(f)
    return out


def _count(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


CODECS = ["vp8", "vp9", "mp4v"] + (["h264_windows"] if sys.platform == "win32" else [])


@pytest.mark.parametrize("codec", CODECS)
def test_writer_produces_readable_file(tmp_path, codec):
    w = VideoWriter(tmp_path / "processed.mp4", 5.0, (160, 120), codec)
    for f in _frames():
        w.write(f)
    path = w.close()
    assert path.exists() and path.stat().st_size > 0
    assert path.suffix == (".webm" if codec in ("vp8", "vp9") else ".mp4")
    assert _count(path) == 6
    assert w.codec == codec


def test_unknown_codec_falls_back(tmp_path):
    w = VideoWriter(tmp_path / "x.mp4", 5.0, (160, 120), "nonexistent")
    w.write(_frames(1)[0])
    w.close()
    expected = "h264_windows" if sys.platform == "win32" else "vp8"
    assert w.codec == expected


def test_mime_and_legacy_setting():
    assert video_mime("a/processed.webm") == "video/webm"
    assert video_mime("processed.mp4") == "video/mp4"
    assert OutputSettings().effective_codec == "h264_windows"
    assert OutputSettings(transcode_h264=False).effective_codec == "mp4v"


@pytest.mark.parametrize("codec", CODECS)
def test_cyrillic_folder(tmp_path, codec):
    """Кодировщик Windows не открывает путей с кириллицей — запись идёт через временный файл."""
    folder = tmp_path / "Обработка видео"
    w = VideoWriter(folder / "processed.mp4", 5.0, (160, 120), codec)
    for f in _frames():
        w.write(f)
    path = w.close()
    assert w.codec == codec and path.parent == folder and path.exists()
    assert _count(path) == 6
    assert [p.name for p in folder.iterdir()] == [path.name]
