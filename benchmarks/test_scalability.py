"""Эксперимент 7: масштабирование по числу людей в кадре (1 / 3 / 5 / 8).

Видео выбираются по полю persons манифеста (или тегу scalability). Измеряются FPS полного пайплайна,
ID Switches и точность распознавания (если в разметке есть employee_id и галерея не пуста).

python benchmarks/test_scalability.py [--recognition] [--max-seconds 40]
"""

from __future__ import annotations

import sys
from collections import Counter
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
)
from benchmarks.metrics import clear_mot
from src.detection.person_detector import ModelLoadError
from src.recognition.face_recognizer import FaceRecognizer
from src.storage.database import Database, EmployeeRepository


def recognition_accuracy(gt, rows, track_map) -> float | None:
    truth = {tid: tr.attributes.get("employee_id") for tid, tr in gt.persons.items()}
    if not any(truth.values()):
        return None
    final: dict[int, Counter] = {}
    for r in rows:
        for t in r["tracks"]:
            if "rs" in t:
                final.setdefault(t["id"], Counter())[(t["rs"], t.get("emp"))] += 1
    ok = n = 0
    for hyp_id, gt_id in track_map.items():
        exp = truth.get(gt_id)
        if hyp_id not in final:
            continue
        n += 1
        status, emp = final[hyp_id].most_common(1)[0][0]
        if (
            exp
            and status == "recognized"
            and str(emp) == str(exp)
            or not exp
            and status != "recognized"
        ):
            ok += 1
    return round(ok / n, 4) if n else None


def main() -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--recognition", action="store_true", help="Включить распознавание лиц")
    args = ap.parse_args()
    settings, videos = setup(args)
    tagged = [v for v in videos if "scalability" in v.tags]
    # видео с тегом scalability приоритетны; иначе — любые с 1/3/5/8 людьми
    videos = tagged or [v for v in videos if v.persons in (1, 3, 5, 8)]
    videos = [v for v in videos if v.annotations and v.annotations.exists()]
    if not videos:
        logger.error("Нет видео для сценариев 1/3/5/8 человек")
        save_result(settings, "test_scalability", {"status": "no_data"}, [])
        return 1
    recognizer = None
    if args.recognition:
        try:
            recognizer = FaceRecognizer(settings.recognition)
            recognizer.set_gallery(
                EmployeeRepository(Database.from_settings(settings), settings).load_gallery(
                    recognizer.model_name
                )
            )
        except ModelLoadError as exc:
            logger.warning("Распознавание отключено: %s", exc)
    rows = []
    for v in sorted(videos, key=lambda x: x.persons or 0):
        res = run_pipeline(
            settings,
            v,
            recognition=recognizer is not None,
            recognizer=recognizer,
            max_seconds=args.max_seconds,
            out_name=f"scale_{v.id}",
        )
        gt, _ = load_gt(v)
        tracks = read_tracks(res.tracks_path)
        hyp = hyp_frames(tracks)
        mot, track_map = clear_mot(gt_frames(gt, sorted(hyp)), hyp)
        rows.append(
            {
                "video": v.id,
                "persons": v.persons,
                "fps": res.stats["mean_fps"],
                "idsw": mot.idsw,
                "mota": mot.mota,
                "recognition_accuracy": (
                    recognition_accuracy(gt, tracks, track_map) if recognizer else None
                ),
                "stage_ms": res.stats["stage_ms"],
            }
        )
    cols = [
        ("persons", "Людей"),
        ("fps", "FPS"),
        ("idsw", "ID Switches"),
        ("mota", "MOTA"),
        ("recognition_accuracy", "Точность распознавания"),
    ]
    bar_chart(
        out_dir(settings) / "scalability.png",
        [str(r["persons"]) for r in rows],
        {"FPS": [r["fps"] for r in rows]},
        "FPS в зависимости от числа людей",
        "кадр/с",
    )
    save_result(
        settings,
        "test_scalability",
        {
            "status": "ok",
            "summary": rows,
            "recognition": recognizer is not None,
            "markdown": {"experiment_7": markdown_table(rows, cols)},
            "charts": ["scalability.png"],
        },
        videos,
    )
    print(markdown_table(rows, cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
