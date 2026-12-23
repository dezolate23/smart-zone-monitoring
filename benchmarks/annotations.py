"""Импорт эталонной разметки: CVAT for video 1.1 (XML), MOT (gt.txt), CSV пребываний в зонах."""

from __future__ import annotations

import csv
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.core.settings import resolve_path

BBox = tuple[float, float, float, float]


@dataclass
class GTTrack:
    track_id: int
    label: str
    boxes: dict[int, BBox] = field(default_factory=dict)  # frame → bbox (только видимые)
    attributes: dict[str, str] = field(default_factory=dict)


@dataclass
class GTStay:
    """Эталонное пребывание человека в зоне."""

    camera_id: int
    zone_id: int
    gt_track_id: int | None
    enter_frame: int
    exit_frame: int | None  # None — человек остаётся в зоне до конца видео
    employee_id: int | None = None
    expected_status: str | None = None

    def duration_s(self, fps: float, n_frames: int) -> float:
        end = self.exit_frame if self.exit_frame is not None else n_frames
        return (end - self.enter_frame) / fps


@dataclass
class GTVideo:
    width: int = 0
    height: int = 0
    n_frames: int = 0
    persons: dict[int, GTTrack] = field(default_factory=dict)
    faces: dict[int, GTTrack] = field(default_factory=dict)

    def frame_boxes(self, frame: int) -> list[tuple[int, BBox]]:
        return [(tid, tr.boxes[frame]) for tid, tr in self.persons.items() if frame in tr.boxes]


def load_cvat_video_xml(path: str | Path) -> GTVideo:
    """CVAT for video 1.1: <track label="person"> с <box frame=.. outside=..>; label="face" — лица."""
    root = ET.parse(path).getroot()
    gt = GTVideo()
    size = root.find("./meta/task/original_size")
    if size is None:
        size = root.find("./meta/job/original_size")
    if size is not None:
        gt.width = int(float(size.findtext("width", "0")))
        gt.height = int(float(size.findtext("height", "0")))
    n = root.findtext("./meta/task/size") or root.findtext("./meta/job/size")
    gt.n_frames = int(n) if n else 0
    for tr in root.iter("track"):
        tid = int(tr.get("id", "0"))
        label = tr.get("label", "person")
        track = GTTrack(tid, label)
        for box in tr.iter("box"):
            if box.get("outside") == "1":
                continue
            f = int(box.get("frame"))
            track.boxes[f] = (
                float(box.get("xtl")),
                float(box.get("ytl")),
                float(box.get("xbr")),
                float(box.get("ybr")),
            )
            for attr in box.iter("attribute"):
                if attr.text:
                    track.attributes[attr.get("name")] = attr.text.strip()
            gt.n_frames = max(gt.n_frames, f + 1)
        if label == "face":
            gt.faces[tid] = track
        else:
            gt.persons[tid] = track
    return gt


def load_mot_gt(path: str | Path, width: int = 0, height: int = 0) -> GTVideo:
    """MOTChallenge gt.txt: frame,id,x,y,w,h,conf,class,vis (кадры с 1)."""
    gt = GTVideo(width=width, height=height)
    with open(path, encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 6:
                continue
            f, tid = int(float(row[0])) - 1, int(float(row[1]))
            x, y, w, h = (float(v) for v in row[2:6])
            if len(row) > 6 and float(row[6]) == 0:
                continue
            gt.persons.setdefault(tid, GTTrack(tid, "person")).boxes[f] = (x, y, x + w, y + h)
            gt.n_frames = max(gt.n_frames, f + 1)
    return gt


def load_annotations(path: str | Path) -> GTVideo:
    p = Path(path)
    if p.suffix.lower() == ".xml":
        return load_cvat_video_xml(p)
    return load_mot_gt(p)


def load_stays(path: str | Path) -> list[GTStay]:
    """CSV: camera_id, zone_id, gt_track_id, enter_frame, exit_frame, employee_id, expected_status."""

    def opt_int(row: dict, key: str) -> int | None:
        v = (row.get(key) or "").strip()
        return int(float(v)) if v else None

    stays = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            stays.append(
                GTStay(
                    camera_id=opt_int(row, "camera_id") or 1,
                    zone_id=int(row["zone_id"]),
                    gt_track_id=opt_int(row, "gt_track_id"),
                    enter_frame=int(float(row["enter_frame"])),
                    exit_frame=opt_int(row, "exit_frame"),
                    employee_id=opt_int(row, "employee_id"),
                    expected_status=(row.get("expected_status") or "").strip() or None,
                )
            )
    return stays


@dataclass
class ManifestVideo:
    id: str
    video: Path
    annotations: Path | None
    events: Path | None
    camera_id: int
    fps: float | None
    persons: int | None
    data_kind: str
    zones: list[dict] | None
    tags: list[str]


def load_manifest(path: str | Path) -> list[ManifestVideo]:
    p = resolve_path(str(path))
    if p is None or not p.exists():
        return []
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out = []
    for v in raw.get("videos", []):
        out.append(
            ManifestVideo(
                id=v["id"],
                video=resolve_path(v["video"]),
                annotations=resolve_path(v["annotations"]) if v.get("annotations") else None,
                events=resolve_path(v["events"]) if v.get("events") else None,
                camera_id=int(v.get("camera_id", 1)),
                fps=v.get("fps"),
                persons=v.get("persons"),
                data_kind=v.get("data_kind", "real"),
                zones=v.get("zones"),
                tags=v.get("tags", []),
            )
        )
    return out
