"""Эксперимент 6: отказоустойчивость — потеря видеосигнала (30 с) и резкое изменение освещения.

Искажения применяются к одному и тому же видео контролируемо:
  * signal_loss_drop  — кадры не поступают 30 с (обрыв RTSP);
  * signal_loss_black — 30 с «чёрного экрана» регистратора;
  * lighting_drop     — с момента T яркость падает до 35 % (выключили часть света);
  * lighting_flash    — вспышка/засветка на 3 с.

python benchmarks/test_robustness.py [--loss-start 20] [--loss-duration 30] [--light-start 70]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import (
    bar_chart,
    base_parser,
    gt_frames,
    hyp_frames,
    load_gt,
    logger,
    markdown_table,
    out_dir,
    read_tracks,
    run_pipeline,
    save_result,
    setup,
    sys_events_from_records,
)
from benchmarks.metrics import _assign, clear_mot, match_zone_events
from src.core.types import FrameData


def make_transform(kind: str, start: float, duration: float):
    def tf(fr: FrameData) -> FrameData | None:
        t = fr.timestamp_s
        if kind == "signal_loss_drop" and start <= t < start + duration:
            return None
        if kind == "signal_loss_black" and start <= t < start + duration:
            fr.image = np.zeros_like(fr.image)
        if kind == "lighting_drop" and t >= start:
            fr.image = (fr.image.astype(np.float32) * 0.35).astype(np.uint8)
        if kind == "lighting_flash" and start <= t < start + 3:
            fr.image = np.clip(fr.image.astype(np.float32) * 2.2 + 40, 0, 255).astype(np.uint8)
        return fr

    return tf


def matched_per_frame(gt, rows) -> dict[int, int]:
    """Число сопровождаемых эталонных людей на каждом обработанном кадре (IoU ≥ 0.5)."""
    return {
        r["frame"]: len(
            _assign(
                gt.frame_boxes(r["frame"]), [(t["id"], tuple(t["bbox"])) for t in r["tracks"]], 0.5
            )
        )
        for r in rows
    }


def recovery_delay(gt, rows, from_t: float, baseline: dict[int, int]) -> float | None:
    """Время от восстановления сигнала / смены освещения до кадра, на котором система снова
    сопровождает не меньше людей, чем в прогоне без искажений на том же кадре."""
    for r in rows:
        if r["t"] < from_t:
            continue
        g = gt.frame_boxes(r["frame"])
        if not g:
            continue
        pairs = _assign(g, [(t["id"], tuple(t["bbox"])) for t in r["tracks"]], 0.5)
        if len(pairs) >= baseline.get(r["frame"], len(g)):
            return round(r["t"] - from_t, 2)
    return None


def main() -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--loss-start", type=float, default=20.0)
    ap.add_argument("--loss-duration", type=float, default=30.0)
    ap.add_argument("--light-start", type=float, default=70.0)
    ap.add_argument(
        "--scenarios",
        default="baseline,signal_loss_drop,signal_loss_black,lighting_drop,lighting_flash",
    )
    args = ap.parse_args()
    if args.tag is None:
        args.tag = "robustness"
    settings, videos = setup(args)
    videos = [v for v in videos if v.annotations and v.annotations.exists()]
    if not videos:
        logger.error("Нет видео с тегом robustness и разметкой")
        save_result(settings, "test_robustness", {"status": "no_data"}, [])
        return 1
    dwell = settings.zones.dwell_threshold_seconds
    tol = settings.benchmark.event_match_tolerance_seconds
    rows = []
    scenarios = args.scenarios.split(",")
    if "baseline" in scenarios:  # базовый прогон нужен первым — от него считается восстановление
        scenarios = ["baseline", *[s for s in scenarios if s != "baseline"]]
    for v in videos:
        gt, stays = load_gt(v)
        baseline_matched: dict[int, int] = {}
        for sc in scenarios:
            if sc.startswith("signal"):
                start, dur, ref_t = (
                    args.loss_start,
                    args.loss_duration,
                    args.loss_start + args.loss_duration,
                )
            else:
                start, dur, ref_t = args.light_start, 3.0, args.light_start
            tf = None if sc == "baseline" else make_transform(sc, start, dur)
            res = run_pipeline(
                settings,
                v,
                max_seconds=args.max_seconds,
                frame_transform=tf,
                out_name=f"rob_{v.id}_{sc}",
            )
            tracks = read_tracks(res.tracks_path)
            if sc == "baseline":
                baseline_matched = matched_per_frame(gt, tracks)
            hyp = hyp_frames(tracks)
            mot, track_map = clear_mot(gt_frames(gt, sorted(hyp)), hyp)
            fps = res.stats["video"]["fps"]
            n_frames = int(res.stats["video"]["duration_s"] * fps)
            m, _ = match_zone_events(
                stays, sys_events_from_records(res.events), fps, n_frames, dwell, track_map, tol
            )
            gt_exits = [s.exit_frame / fps for s in stays if s.exit_frame is not None]
            exits = [e for e in res.events if e["event_type"] == "zone_exit"]
            false_exits = sum(
                1 for e in exits if not any(abs(e["video_position_s"] - g) <= tol for g in gt_exits)
            )
            rows.append(
                {
                    "video": v.id,
                    "scenario": sc,
                    "idsw": mot.idsw,
                    "mota": mot.mota,
                    "false_enter": m.fp,
                    "missed_enter": m.fn,
                    "false_exit": false_exits,
                    "recovery_s": (
                        None
                        if sc == "baseline"
                        else recovery_delay(gt, tracks, ref_t, baseline_matched)
                    ),
                    "no_signal_frames": res.stats.get("no_signal_frames"),
                    "fps": res.stats["mean_fps"],
                }
            )
            logger.info(
                "%s / %s: IDSW=%d, ложн. входов=%d, ложн. выходов=%d",
                v.id,
                sc,
                mot.idsw,
                m.fp,
                false_exits,
            )
    cols = [
        ("video", "Видео"),
        ("scenario", "Сценарий"),
        ("idsw", "ID Switches"),
        ("false_enter", "Ложные входы"),
        ("false_exit", "Ложные выходы"),
        ("missed_enter", "Пропущенные входы"),
        ("recovery_s", "Восстановление, с"),
        ("mota", "MOTA"),
    ]
    bar_chart(
        out_dir(settings) / "robustness.png",
        [r["scenario"] for r in rows],
        {
            "ID Switches": [r["idsw"] for r in rows],
            "Ложные вх.+вых.": [r["false_enter"] + r["false_exit"] for r in rows],
        },
        "Отказоустойчивость",
        "количество",
    )
    save_result(
        settings,
        "test_robustness",
        {
            "status": "ok",
            "summary": rows,
            "params": {
                "loss_start": args.loss_start,
                "loss_duration": args.loss_duration,
                "light_start": args.light_start,
                "zones": settings.zones.model_dump(),
                "tracker": settings.tracking.algorithm,
            },
            "markdown": {"experiment_6": markdown_table(rows, cols)},
            "charts": ["robustness.png"],
        },
        videos,
    )
    print(markdown_table(rows, cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
