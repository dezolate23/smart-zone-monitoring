"""Общие функции экспериментов: прогон пайплайна, повтор событий по сохранённым трекам, сохранение отчётов."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.annotations import (  # noqa: E402
    GTVideo,
    ManifestVideo,
    load_annotations,
    load_manifest,
    load_stays,
)
from benchmarks.metrics import SysEvent  # noqa: E402
from src.core.logging_setup import setup_logging  # noqa: E402
from src.core.pipeline import Pipeline, PipelineOptions, RunResult, environment_info  # noqa: E402
from src.core.settings import Settings, ZoneSettings, load_settings, resolve_path  # noqa: E402
from src.core.types import EventType  # noqa: E402
from src.storage.event_logger import EventLogger  # noqa: E402
from src.zones.event_detector import ZoneEventDetector, ZoneObservation  # noqa: E402
from src.zones.zone_checker import create_zone_checker, is_bottom_occluded  # noqa: E402
from src.zones.zone_manager import Zone, ZoneManager  # noqa: E402

logger = logging.getLogger("benchmarks")


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=None, help="Путь к config.yaml")
    ap.add_argument(
        "--manifest", default=None, help="Манифест набора данных (по умолчанию из конфигурации)"
    )
    ap.add_argument(
        "--videos", default=None, help="Список id видео через запятую (по умолчанию все подходящие)"
    )
    ap.add_argument(
        "--max-seconds", type=float, default=None, help="Ограничить длительность каждого видео"
    )
    ap.add_argument("--process-fps", type=float, default=None)
    ap.add_argument("--tag", default=None, help="Фильтр видео по тегу манифеста")
    return ap


def setup(args: argparse.Namespace) -> tuple[Settings, list[ManifestVideo]]:
    settings = load_settings(args.config)
    setup_logging("WARNING" if settings.logging.level == "INFO" else settings.logging.level, "text")
    logging.getLogger("benchmarks").setLevel(logging.INFO)
    seed = settings.benchmark.seed
    random.seed(seed)
    np.random.seed(seed)
    if args.process_fps:
        settings.video.process_fps = args.process_fps
    videos = load_manifest(args.manifest or settings.benchmark.manifest)
    if args.videos:
        wanted = set(args.videos.split(","))
        videos = [v for v in videos if v.id in wanted]
    if getattr(args, "tag", None):
        videos = [v for v in videos if args.tag in v.tags]
    videos = [v for v in videos if v.video and v.video.exists()]
    return settings, videos


def data_kind(videos: list[ManifestVideo]) -> str:
    kinds = {v.data_kind for v in videos}
    return "demo" if kinds == {"demo"} else ("mixed" if "demo" in kinds else "real")


def zone_manager_for(video: ManifestVideo, settings: Settings) -> ZoneManager:
    zm = ZoneManager(None, max_zones_per_camera=max(settings.zones.max_zones_per_camera, 16))
    if video.zones:
        for z in video.zones:
            zm.upsert(Zone.model_validate(z), persist=False)
    else:
        file_zm = ZoneManager(resolve_path(settings.zones.file))
        for z in file_zm.list_zones(camera_id=video.camera_id):
            zm.upsert(z, persist=False)
    return zm


def load_gt(video: ManifestVideo):
    gt = (
        load_annotations(video.annotations)
        if video.annotations and video.annotations.exists()
        else None
    )
    stays = load_stays(video.events) if video.events and video.events.exists() else []
    return gt, stays


def run_pipeline(
    settings: Settings,
    video: ManifestVideo,
    *,
    tracker: str | None = None,
    zone_method: str | None = None,
    recognition: bool = False,
    model: str | None = None,
    strategy: str | None = None,
    max_seconds: float | None = None,
    frame_transform=None,
    recognizer=None,
    out_name: str = "bench",
) -> RunResult:
    opts = PipelineOptions.from_settings(
        settings,
        tracker=tracker,
        zone_method=zone_method,
        recognition_model=model,
        strategy=strategy,
        max_seconds=max_seconds,
    )
    opts.recognition_enabled = recognition
    opts.save_video = False
    opts.save_frames = False
    opts.save_tracks = True
    out_dir = resolve_path(settings.benchmark.output_dir) / "runs" / out_name
    pipe = Pipeline(
        settings,
        opts,
        zone_manager=zone_manager_for(video, settings),
        db=None,
        recognizer=recognizer,
        event_logger=EventLogger(None, None, None, None),
        output_dir=out_dir,
    )
    return pipe.run(str(video.video), camera_id=video.camera_id, frame_transform=frame_transform)


def read_tracks(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def hyp_frames(rows: list[dict[str, Any]]) -> dict[int, list[tuple[int, tuple]]]:
    return {r["frame"]: [(t["id"], tuple(t["bbox"])) for t in r["tracks"]] for r in rows}


def gt_frames(gt: GTVideo, frames: list[int]) -> dict[int, list[tuple[int, tuple]]]:
    return {f: gt.frame_boxes(f) for f in frames}


def replay_zone_events(
    rows: list[dict[str, Any]],
    zones: list[Zone],
    method: str,
    zone_settings: ZoneSettings,
    dwell_override: float | None = None,
    camera_id: int = 1,
) -> list[SysEvent]:
    """Повтор FSM по сохранённым трекам: все методы проверяются на ОДНИХ И ТЕХ ЖЕ треках."""
    checker = create_zone_checker(method, zone_settings)
    fsm = ZoneEventDetector(zone_settings)
    out: list[SysEvent] = []
    for r in rows:
        if r.get("gap"):
            fsm.notify_gap(camera_id, r["gap"])
        w, h = r["w"], r["h"]
        obs = []
        boxes = [tuple(t["bbox"]) for t in r["tracks"]]
        for t in r["tracks"]:
            bbox = tuple(t["bbox"])
            occluded = zone_settings.occlusion_handling and is_bottom_occluded(
                bbox, boxes, h, zone_settings.occlusion_tolerance_ratio
            )
            kps = None
            if t.get("ankles"):
                kps = np.zeros((17, 3), np.float32)
                kps[15], kps[16] = t["ankles"][0], t["ankles"][1]
            for z in zones:
                res = checker.check(tuple(t["bbox"]), z.pixel_polygon(w, h), kps)
                x1, _, x2, y2 = t["bbox"]
                point = res.points[0] if res.points else ((x1 + x2) / 2, y2)
                dwell = (
                    dwell_override
                    if dwell_override is not None
                    else (
                        z.dwell_threshold_seconds
                        if z.dwell_threshold_seconds is not None
                        else zone_settings.dwell_threshold_seconds
                    )
                )
                obs.append(
                    ZoneObservation(
                        t["id"],
                        z.zone_id,
                        None if occluded else res.inside,
                        point,
                        dwell,
                        z.name,
                        bbox,
                    )
                )
        upd = fsm.update(camera_id, r["t"], obs, math.hypot(w, h))
        enters = {
            (e.track_id, e.zone_id): e for e in upd.events if e.event_type == EventType.ZONE_ENTER
        }
        for e in upd.events:
            if e.event_type == EventType.ZONE_DWELL_CONFIRMED:
                en = enters.get((e.track_id, e.zone_id))
                out.append(
                    SysEvent(
                        e.track_id,
                        e.zone_id,
                        en.timestamp_s if en else e.timestamp_s,
                        e.detected_at_s,
                    )
                )
    return out


def sys_events_from_records(records: list[dict[str, Any]]) -> list[SysEvent]:
    """Подтверждённые входы из журнала пайплайна; итоговый статус учитывает access_status_changed."""
    enters = {
        (r["track_id"], r["zone_id"], round(r["details"]["detected_at_s"], 2)): r
        for r in records
        if r["event_type"] == "zone_enter"
    }
    out = []
    for r in records:
        if r["event_type"] != "zone_dwell_confirmed":
            continue
        en = enters.get((r["track_id"], r["zone_id"], round(r["details"]["detected_at_s"], 2)))
        ev = SysEvent(
            r["track_id"],
            r["zone_id"],
            en["video_position_s"] if en else r["video_position_s"],
            r["details"]["detected_at_s"],
            r["access_status"],
        )
        later = [
            x
            for x in records
            if x["event_type"] == "access_status_changed"
            and x["track_id"] == r["track_id"]
            and x["zone_id"] == r["zone_id"]
            and x["video_position_s"] >= r["video_position_s"]
        ]
        if later:
            ev.status = max(later, key=lambda x: x["video_position_s"])["access_status"]
        out.append(ev)
    return out


# ---------------------------------------------------------------- отчёты
def out_dir(settings: Settings) -> Path:
    p = resolve_path(settings.benchmark.output_dir)
    assert p is not None
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_result(
    settings: Settings, name: str, payload: dict[str, Any], videos: list[ManifestVideo]
) -> Path:
    payload = {
        "experiment": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_kind": data_kind(videos) if videos else "none",
        "videos": [{"id": v.id, "data_kind": v.data_kind, "persons": v.persons} for v in videos],
        "seed": settings.benchmark.seed,
        "environment": environment_info(),
        **payload,
    }
    if payload["data_kind"] == "demo":
        payload["warning"] = (
            "DEMO: метрики рассчитаны на синтетических данных и подтверждают только "
            "работоспособность механизма оценки, а не качество алгоритмов."
        )
    path = out_dir(settings) / f"{name}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    logger.info("Результаты сохранены: %s", path)
    return path


def markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)

    head = "| " + " | ".join(t for _, t in columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(fmt(r.get(k)) for k, _ in columns) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def bar_chart(
    path: Path, labels: list[str], series: dict[str, list[float | None]], title: str, ylabel: str
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=110)
    n = len(series)
    width = 0.8 / max(1, n)
    x = np.arange(len(labels))
    for i, (name, values) in enumerate(series.items()):
        vals = [np.nan if v is None else v for v in values]
        ax.bar(x + (i - (n - 1) / 2) * width, vals, width, label=name)
    ax.set_xticks(x, labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    if n > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def line_chart(
    path: Path,
    series: dict[str, tuple[list[float], list[float]]],
    title: str,
    xlabel: str,
    ylabel: str,
    xlog: bool = False,
) -> None:
    """Линии по точкам (ROC, «точность — полнота», «ошибка — отказ»): одна линия на модель."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=110)
    drawn = 0
    for name, (xs, ys) in series.items():
        pts = [(x, y) for x, y in zip(xs, ys, strict=True) if x is not None and y is not None]
        if xlog:
            pts = [(x, y) for x, y in pts if x > 0]
        if pts:
            ax.plot(*zip(*pts, strict=True), marker=".", linewidth=1.6, label=name)
            drawn += 1
    if not drawn:
        ax.text(0.5, 0.5, "нет данных для графика", ha="center", va="center")
    if xlog:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    if drawn > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
