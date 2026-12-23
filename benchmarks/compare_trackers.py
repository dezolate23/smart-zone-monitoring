"""Эксперимент 2: ByteTrack vs BoT-SORT.

Метрики: ID Switches, Fragments, MOTA (CLEAR MOT) и IDF1/IDP/IDR — доля кадров, где человек
сохраняет «свой» номер трека на всём видео (глобальное сопоставление номеров).

Детекции вычисляются один раз и подаются обоим трекерам (честное сравнение ассоциации);
время трекинга меряется отдельно. FPS полного пайплайна — отдельным прогоном Pipeline.

python benchmarks/compare_trackers.py [--full-pipeline] [--max-seconds 60]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import (
    bar_chart,
    base_parser,
    gt_frames,
    load_gt,
    logger,
    markdown_table,
    out_dir,
    run_pipeline,
    save_result,
    setup,
)
from benchmarks.metrics import clear_mot, id_metrics
from src.core.pipeline import get_detector
from src.core.video_processor import VideoProcessor
from src.tracking.botsort_tracker import TRACKERS, create_tracker

TRACKER_RU = {"bytetrack": "ByteTrack", "botsort": "BoT-SORT"}


def detections_cache(settings, video, max_seconds):
    det = get_detector(settings, use_pose=False)
    vp = VideoProcessor(settings.video, str(video.video), video.camera_id)
    cache, det_ms = {}, 0.0
    try:
        for fr in vp.frames(max_seconds):
            t0 = time.perf_counter()
            cache[fr.frame_index] = det.detect(fr.image)
            det_ms += (time.perf_counter() - t0) * 1000
    finally:
        vp.release()
    return cache, det_ms / max(1, len(cache))


def main() -> int:
    ap = base_parser(__doc__)
    ap.add_argument(
        "--full-pipeline", action="store_true", help="Дополнительно замерить FPS полного пайплайна"
    )
    args = ap.parse_args()
    settings, videos = setup(args)
    videos = [v for v in videos if v.annotations and v.annotations.exists()]
    if not videos:
        logger.error("Нет видео с разметкой треков (CVAT/MOT)")
        save_result(settings, "compare_trackers", {"status": "no_data"}, [])
        return 1
    agg = {
        name: {
            "idsw": 0,
            "fragments": 0,
            "fp": 0,
            "fn": 0,
            "gt": 0,
            "matches": 0,
            "idtp": 0,
            "idfp": 0,
            "idfn": 0,
            "ms": [],
            "fps": [],
        }
        for name in TRACKERS
    }
    per_video = []
    for v in videos:
        logger.info("Видео %s: детекция…", v.id)
        cache, det_ms = detections_cache(settings, v, args.max_seconds)
        gt, _ = load_gt(v)
        for name in TRACKERS:
            tracker = create_tracker(name, settings.tracking, settings.video.process_fps)
            vp = VideoProcessor(settings.video, str(v.video), v.camera_id)
            hyp, ms = {}, 0.0
            try:
                for fr in vp.frames(args.max_seconds):
                    t0 = time.perf_counter()
                    tracks = tracker.update(cache.get(fr.frame_index, []), fr.image, fr.timestamp_s)
                    ms += (time.perf_counter() - t0) * 1000
                    hyp[fr.frame_index] = [(t.track_id, t.bbox) for t in tracks]
            finally:
                vp.release()
            gtf = gt_frames(gt, sorted(hyp))
            mot, _ = clear_mot(gtf, hyp)
            idm = id_metrics(gtf, hyp)
            row = {
                "video": v.id,
                "tracker": name,
                **mot.__dict__,
                **idm.__dict__,
                "tracking_ms": round(ms / max(1, len(hyp)), 3),
                "detection_ms": round(det_ms, 2),
            }
            if args.full_pipeline:
                res = run_pipeline(
                    settings,
                    v,
                    tracker=name,
                    max_seconds=args.max_seconds,
                    out_name=f"trk_{v.id}_{name}",
                )
                row["pipeline_fps"] = res.stats["mean_fps"]
                agg[name]["fps"].append(res.stats["mean_fps"])
            per_video.append(row)
            a = agg[name]
            a["idsw"] += mot.idsw
            a["fragments"] += mot.fragments
            a["fp"] += mot.fp
            a["fn"] += mot.fn
            a["gt"] += mot.gt_count
            a["matches"] += mot.matches
            a["idtp"] += idm.idtp
            a["idfp"] += idm.idfp
            a["idfn"] += idm.idfn
            a["ms"].append(row["tracking_ms"])
    summary = []
    for name, a in agg.items():
        mota = 1 - (a["fn"] + a["fp"] + a["idsw"]) / a["gt"] if a["gt"] else 0.0
        idf1_den = 2 * a["idtp"] + a["idfp"] + a["idfn"]
        summary.append(
            {
                "tracker": name,
                "tracker_ru": TRACKER_RU[name],
                "idsw": a["idsw"],
                "fragments": a["fragments"],
                "mota": round(mota, 4),
                "idf1": round(2 * a["idtp"] / idf1_den, 4) if idf1_den else 0.0,
                "tracking_ms": round(sum(a["ms"]) / len(a["ms"]), 3) if a["ms"] else None,
                "pipeline_fps": round(sum(a["fps"]) / len(a["fps"]), 2) if a["fps"] else None,
            }
        )
    cols = [
        ("tracker_ru", "Трекер"),
        ("idsw", "ID Switches"),
        ("fragments", "Fragments"),
        ("mota", "MOTA"),
        ("idf1", "IDF1"),
        ("tracking_ms", "Трекинг, мс/кадр"),
        ("pipeline_fps", "FPS пайплайна"),
    ]
    bar_chart(
        out_dir(settings) / "compare_trackers.png",
        [r["tracker_ru"] for r in summary],
        {
            "ID Switches": [r["idsw"] for r in summary],
            "Fragments": [r["fragments"] for r in summary],
        },
        "Сравнение трекеров",
        "количество",
    )
    save_result(
        settings,
        "compare_trackers",
        {
            "status": "ok",
            "summary": summary,
            "per_video": per_video,
            "params": {
                "tracking": settings.tracking.model_dump(),
                "detector": settings.detection.model,
                "process_fps": settings.video.process_fps,
                "iou_threshold": 0.5,
            },
            "markdown": {"experiment_2": markdown_table(summary, cols)},
            "charts": ["compare_trackers.png"],
        },
        videos,
    )
    print(markdown_table(summary, cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
