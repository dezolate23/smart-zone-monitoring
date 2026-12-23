"""Эксперимент 4: стратегии распознавания (каждый кадр / при входе / лучший кадр).

Для каждой стратегии — полный прогон пайплайна на одних и тех же видео. Итоговый статус
события (с учётом access_status_changed) сравнивается с эталонным expected_status из CSV.
Галерея сотрудников берётся из БД приложения (раздел «Сотрудники»).

python benchmarks/compare_strategies.py [--model arcface] [--max-seconds 60]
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
    run_pipeline,
    save_result,
    setup,
    sys_events_from_records,
)
from benchmarks.metrics import STATUSES, clear_mot, match_zone_events, status_confusion
from src.detection.person_detector import ModelLoadError
from src.recognition.face_recognizer import FaceRecognizer
from src.recognition.recognition_scheduler import STRATEGIES
from src.storage.database import Database, EmployeeRepository

STRATEGY_RU = {"every_frame": "Каждый кадр", "on_entry": "При входе", "best_frame": "Лучший кадр"}
STATUS_RU = {
    "allowed": "Допущен",
    "denied": "Нет допуска",
    "unknown": "Неизвестный",
    "uncertain": "Неопределённо",
    "пропущен": "Вход не найден",
}


def main() -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    settings, videos = setup(args)
    videos = [v for v in videos if v.events and v.events.exists()]
    if not videos:
        logger.error("Нет видео с эталонными событиями")
        save_result(settings, "compare_strategies", {"status": "no_data"}, [])
        return 1
    model = args.model or settings.recognition.model
    try:
        recognizer = FaceRecognizer(settings.recognition.model_copy(update={"model": model}), model)
    except ModelLoadError as exc:
        logger.error("Модель распознавания недоступна: %s", exc)
        save_result(settings, "compare_strategies", {"status": f"model_unavailable: {exc}"}, videos)
        return 1
    recognizer.set_gallery(
        EmployeeRepository(Database.from_settings(settings), settings).load_gallery(model)
    )
    logger.info("Галерея: %d сотрудников", len(recognizer.gallery))
    dwell = settings.zones.dwell_threshold_seconds
    tol = settings.benchmark.event_match_tolerance_seconds
    rows, confusion_rows, confusion_by_strategy = [], [], {}
    for strategy in STRATEGIES:
        correct = total = 0
        status_pairs: list[tuple[str, str | None]] = []
        fps, rec = (
            [],
            {
                "embeddings": 0,
                "face_detections": 0,
                "embed_ms_total": 0.0,
                "face_detect_ms_total": 0.0,
            },
        )
        rec_ms, verdict_delay = [], []
        for v in videos:
            res = run_pipeline(
                settings,
                v,
                recognition=True,
                model=model,
                strategy=strategy,
                max_seconds=args.max_seconds,
                recognizer=recognizer,
                out_name=f"strat_{v.id}_{strategy}",
            )
            fps.append(res.stats["mean_fps"])
            for k in rec:
                rec[k] += res.stats["recognition"][k]
            rec_ms.append(res.stats["stage_ms"].get("recognition_ms", 0.0))
            gt, stays = load_gt(v)
            fpsv = res.stats["video"]["fps"]
            n_frames = int(res.stats["video"]["duration_s"] * fpsv)
            if args.max_seconds:
                n_frames = min(n_frames, int(args.max_seconds * fpsv))
                stays = [s for s in stays if s.enter_frame < n_frames]
            track_map = None
            if gt is not None:
                hyp = hyp_frames(read_tracks(res.tracks_path))
                _, track_map = clear_mot(gt_frames(gt, sorted(hyp)), hyp)
            m, matched = match_zone_events(
                stays, sys_events_from_records(res.events), fpsv, n_frames, dwell, track_map, tol
            )
            labelled = [
                s for s in stays if s.expected_status and s.duration_s(fpsv, n_frames) >= dwell
            ]
            total += len(labelled)
            found = set()
            for s, ev in matched:
                if s.expected_status and ev.status == s.expected_status:
                    correct += 1
                if s.expected_status:
                    status_pairs.append((s.expected_status, ev.status))
                    found.add(id(s))
                verdict_delay.append(ev.detected_s - s.enter_frame / fpsv)
            status_pairs += [(s.expected_status, None) for s in labelled if id(s) not in found]
        conf = status_confusion(status_pairs)
        confusion_by_strategy[strategy] = conf
        for truth, counts in conf["table"].items():
            if sum(counts.values()):
                confusion_rows.append(
                    {
                        "strategy_ru": STRATEGY_RU[strategy],
                        "truth": STATUS_RU[truth],
                        **{STATUS_RU[k]: v for k, v in counts.items()},
                    }
                )
        rows.append(
            {
                "strategy": strategy,
                "strategy_ru": STRATEGY_RU[strategy],
                "correct_status_ratio": round(correct / total, 4) if total else None,
                "labelled_events": total,
                "missed_violations": conf["missed_violations"],
                "false_alarms": conf["false_alarms"],
                "fps": round(sum(fps) / len(fps), 2),
                "recognition_ms_per_frame": round(sum(rec_ms) / len(rec_ms), 2),
                "embeddings": rec["embeddings"],
                "face_detections": rec["face_detections"],
                "embed_ms_total": round(rec["embed_ms_total"], 1),
                "verdict_delay_s": (
                    round(sum(verdict_delay) / len(verdict_delay), 2) if verdict_delay else None
                ),
            }
        )
    cols = [
        ("strategy_ru", "Стратегия"),
        ("correct_status_ratio", "Доля верных статусов"),
        ("missed_violations", "Пропущено нарушений"),
        ("false_alarms", "Ложных тревог"),
        ("fps", "FPS"),
        ("recognition_ms_per_frame", "Распознавание, мс/кадр"),
        ("embeddings", "Вызовов embedding"),
        ("face_detections", "Детекций лиц"),
        ("verdict_delay_s", "Вход → вердикт, с"),
    ]
    confusion_cols = [("strategy_ru", "Стратегия"), ("truth", "Эталонный статус")] + [
        (STATUS_RU[k], STATUS_RU[k]) for k in (*STATUSES, "пропущен")
    ]
    bar_chart(
        out_dir(settings) / "compare_strategies.png",
        [r["strategy_ru"] for r in rows],
        {"FPS": [r["fps"] for r in rows]},
        "Стратегии распознавания: FPS",
        "кадр/с",
    )
    save_result(
        settings,
        "compare_strategies",
        {
            "status": "ok",
            "model": model,
            "gallery_size": len(recognizer.gallery),
            "summary": rows,
            "threshold": recognizer.threshold.__dict__,
            "params": {"recognition": settings.recognition.model_dump(), "dwell_s": dwell},
            "status_confusion": confusion_rows,
            "status_confusion_raw": confusion_by_strategy,
            "markdown": {
                "experiment_4": markdown_table(rows, cols),
                "status_confusion": markdown_table(confusion_rows, confusion_cols),
            },
            "charts": ["compare_strategies.png"],
        },
        videos,
    )
    print(markdown_table(rows, cols), end="\n\n")
    print(markdown_table(confusion_rows, confusion_cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
