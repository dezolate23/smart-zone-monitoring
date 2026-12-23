"""Эксперименты 1 и 5: методы определения входа в зону и влияние порога времени (1/3/5 с).

Детекция (pose-модель — чтобы у всех методов были одни и те же рамки и щиколотки) и трекинг
выполняются ОДИН раз на видео; затем FSM повторяется для каждого метода и порога на одних и тех же треках.

python benchmarks/compare_zones.py [--thresholds 1,3,5] [--max-seconds 60]
"""

from __future__ import annotations

import sys
from pathlib import Path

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
    replay_zone_events,
    run_pipeline,
    save_result,
    setup,
    zone_manager_for,
)
from benchmarks.metrics import clear_mot, match_zone_events
from src.zones.zone_checker import ZONE_METHODS

METHOD_RU = {
    "center": "Центр bbox",
    "bottom_center": "Нижняя середина",
    "area_overlap": "Площадь пересечения",
    "ankles": "Щиколотки",
}


def main() -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--thresholds", default="1,3,5")
    ap.add_argument("--tracker", default=None)
    args = ap.parse_args()
    settings, videos = setup(args)
    videos = [v for v in videos if v.events and v.events.exists()]
    if not videos:
        logger.error("Нет видео с эталонными событиями (events CSV). См. docs/evaluation.md")
        save_result(settings, "compare_zones", {"status": "no_data"}, [])
        return 1
    thresholds = [float(x) for x in args.thresholds.split(",")]
    tol = settings.benchmark.event_match_tolerance_seconds
    agg: dict[tuple[str, float], dict] = {}
    per_video = []
    for v in videos:
        logger.info("Видео %s: детекция и трекинг (pose)…", v.id)
        res = run_pipeline(
            settings,
            v,
            tracker=args.tracker,
            zone_method="ankles",
            max_seconds=args.max_seconds,
            out_name=f"zones_{v.id}",
        )
        rows = read_tracks(res.tracks_path)
        gt, stays = load_gt(v)
        fps = res.stats["video"]["fps"]
        n_frames = int(res.stats["video"]["duration_s"] * fps)
        if args.max_seconds:
            n_frames = min(n_frames, int(args.max_seconds * fps))
            stays = [s for s in stays if s.enter_frame < n_frames]
        track_map = None
        if gt is not None:
            hyp = hyp_frames(rows)
            _, track_map = clear_mot(gt_frames(gt, sorted(hyp)), hyp)
        zones = zone_manager_for(v, settings).list_zones(camera_id=v.camera_id, active_only=True)
        for method in ZONE_METHODS:
            for thr in thresholds:
                events = replay_zone_events(rows, zones, method, settings.zones, thr, v.camera_id)
                m, _ = match_zone_events(stays, events, fps, n_frames, thr, track_map, tol)
                per_video.append(
                    {"video": v.id, "method": method, "threshold_s": thr, **m.as_dict()}
                )
                a = agg.setdefault(
                    (method, thr),
                    {
                        "tp": 0,
                        "fp": 0,
                        "fn": 0,
                        "fp_boundary": 0,
                        "fp_short": 0,
                        "fp_duplicate": 0,
                        "lat": [],
                        "positives": 0,
                    },
                )
                for k in ("tp", "fp", "fn", "fp_boundary", "fp_short", "fp_duplicate", "positives"):
                    a[k] += getattr(m, k)
                if m.latency_mean_s is not None:
                    a["lat"] += [m.latency_mean_s] * m.tp
    summary = []
    for (method, thr), a in agg.items():
        p = a["tp"] / (a["tp"] + a["fp"]) if a["tp"] + a["fp"] else 0.0
        r = a["tp"] / a["positives"] if a["positives"] else 0.0
        summary.append(
            {
                "method": method,
                "method_ru": METHOD_RU[method],
                "threshold_s": thr,
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
                "false_events": a["fp"],
                "fp_boundary": a["fp_boundary"],
                "fp_short": a["fp_short"],
                "fp_duplicate": a["fp_duplicate"],
                "positives": a["positives"],
                "latency_s": round(sum(a["lat"]) / len(a["lat"]), 3) if a["lat"] else None,
            }
        )
    cols = [
        ("method_ru", "Метод"),
        ("threshold_s", "Порог, с"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("false_events", "Ложные события"),
        ("fp_boundary", "из них у границы"),
        ("latency_s", "Задержка, с"),
    ]
    main_thr = (
        settings.zones.dwell_threshold_seconds
        if settings.zones.dwell_threshold_seconds in thresholds
        else thresholds[0]
    )
    exp1 = [r for r in summary if r["threshold_s"] == main_thr]
    exp5 = sorted(summary, key=lambda r: (r["method"], r["threshold_s"]))
    od = out_dir(settings)
    labels = [METHOD_RU[r["method"]] for r in exp1]
    bar_chart(
        od / "compare_zones.png",
        labels,
        {"Precision": [r["precision"] for r in exp1], "Recall": [r["recall"] for r in exp1]},
        f"Методы проверки зоны (порог {main_thr:g} с)",
        "значение",
    )
    bar_chart(
        od / "dwell_thresholds.png",
        [f"{t:g} с" for t in thresholds],
        {
            METHOD_RU[m]: [
                next(
                    r["false_events"] for r in summary if r["method"] == m and r["threshold_s"] == t
                )
                for t in thresholds
            ]
            for m in ZONE_METHODS
        },
        "Ложные события в зависимости от порога времени",
        "ложные события",
    )
    save_result(
        settings,
        "compare_zones",
        {
            "status": "ok",
            "main_threshold_s": main_thr,
            "summary": summary,
            "per_video": per_video,
            "params": {
                "tolerance_s": tol,
                "process_fps": settings.video.process_fps,
                "tracker": args.tracker or settings.tracking.algorithm,
                "zones": settings.zones.model_dump(),
            },
            "markdown": {
                "experiment_1": markdown_table(exp1, cols),
                "experiment_5": markdown_table(exp5, cols),
            },
            "charts": ["compare_zones.png", "dwell_thresholds.png"],
        },
        videos,
    )
    print(markdown_table(exp1, cols))
    print()
    print(markdown_table(exp5, cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
