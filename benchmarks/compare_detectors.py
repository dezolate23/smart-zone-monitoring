"""Эксперимент 8: сравнение детекторов людей (RTMDet-tiny, YOLO11n и др.) по разметке рамок.

Каждая модель запускается с низким порогом уверенности (--min-confidence), чтобы построить кривую
«точность — полнота» по всем порогам. Метрики:
  AP50 — площадь под кривой при совпадении рамок IoU ≥ 0,5 (как в PASCAL VOC);
  лучший F1 и порог, при котором он достигается;
  точность и полнота при рабочем пороге системы (detection.confidence) с 95 % интервалами
  (бутстреп по кадрам);
  полнота по высоте человека в кадре: теряются ли дальние (мелкие) люди;
  время детекции на кадр.

python benchmarks/compare_detectors.py [--models models/rtmdet_tiny_coco.onnx,models/yolo11n.pt]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import (
    bar_chart,
    base_parser,
    line_chart,
    load_gt,
    logger,
    markdown_table,
    out_dir,
    save_result,
    setup,
)
from benchmarks.metrics import (
    bootstrap_ci,
    detection_at,
    detection_pr,
    precision_recall,
    recall_by_size,
)
from src.core.settings import resolve_path
from src.core.video_processor import VideoProcessor
from src.detection.person_detector import ModelLoadError, PersonDetector


def default_models(settings) -> list[str]:
    models = [settings.detection.model]
    for extra in ("models/rtmdet_tiny_coco.onnx", "models/yolo11n.pt"):
        p = resolve_path(extra)
        if extra not in models and p is not None and p.exists():
            models.append(extra)
    return models


def operating_confidence(model: str, settings) -> float:
    """Рабочий порог: для текущей модели системы — из настроек, для остальных — их обычный."""
    if model == settings.detection.model:
        return settings.detection.confidence
    return 0.35 if model.lower().endswith(".onnx") else 0.5


def fmt_ci(ci) -> str | None:
    return None if ci is None else f"{ci[0]:.3f}–{ci[1]:.3f}"


def main() -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--models", default=None, help="Файлы моделей через запятую")
    ap.add_argument("--min-confidence", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.5, help="Порог IoU совпадения рамок")
    ap.add_argument("--boot", type=int, default=300, help="Повторов бутстрепа")
    args = ap.parse_args()
    settings, videos = setup(args)
    videos = [v for v in videos if v.annotations and v.annotations.exists()]
    if not videos:
        logger.error("Нет видео с разметкой рамок (CVAT/MOT)")
        save_result(settings, "compare_detectors", {"status": "no_data"}, [])
        return 1
    seed = settings.benchmark.seed
    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else default_models(settings)
    )

    gts = {v.id: load_gt(v)[0] for v in videos}
    gt_boxes: dict[tuple[str, int], list] = {}  # эталонные рамки обработанных кадров
    summary, size_rows, curves = [], [], {}
    for model in models:
        ds = settings.detection.model_copy(
            update={"model": model, "confidence": args.min_confidence}
        )
        try:
            det = PersonDetector(ds)
        except ModelLoadError as exc:
            logger.warning("Модель %s пропущена: %s", model, exc)
            summary.append({"model": Path(model).name, "status": f"unavailable: {exc}"})
            continue
        logger.info("Детекция: %s", model)
        dets: dict[tuple[str, int], list] = {}
        times = []
        for v in videos:  # кадры с частотой обработки системы (video.process_fps)
            vp = VideoProcessor(settings.video, str(v.video), v.camera_id)
            try:
                for fr in vp.frames(args.max_seconds):
                    t0 = time.perf_counter()
                    out = det.detect(fr.image)
                    times.append((time.perf_counter() - t0) * 1000)
                    key = (v.id, fr.frame_index)
                    dets[key] = [(d.bbox, d.confidence) for d in out]
                    if key not in gt_boxes:
                        gt_boxes[key] = [b for _, b in gts[v.id].frame_boxes(fr.frame_index)]
            finally:
                vp.release()
        name = Path(model).name
        conf = operating_confidence(model, settings)
        pr = detection_pr(gt_boxes, dets, args.iou)
        curves[name] = pr["curve"]
        rows = detection_at(gt_boxes, dets, conf, args.iou)
        p, r = precision_recall(rows)
        keys = list(dets)
        ap_ci = bootstrap_ci(
            keys,
            lambda s, _d=dets: detection_pr(
                {i: gt_boxes[k] for i, k in enumerate(s)},
                {i: _d[k] for i, k in enumerate(s)},
                args.iou,
            )["ap"],
            n_boot=args.boot,
            seed=seed,
        )
        summary.append(
            {
                "model": name,
                "ap50": pr["ap"],
                "ap50_ci": fmt_ci(ap_ci),
                "best_f1": pr.get("best_f1"),
                "best_f1_confidence": pr.get("best_f1_confidence"),
                "confidence": conf,
                "precision": round(p, 4),
                "precision_ci": fmt_ci(
                    bootstrap_ci(rows, lambda s: precision_recall(s)[0], seed=seed)
                ),
                "recall": round(r, 4),
                "recall_ci": fmt_ci(
                    bootstrap_ci(rows, lambda s: precision_recall(s)[1], seed=seed)
                ),
                "detect_ms": round(sum(times) / len(times), 2) if times else None,
                "frames": len(rows),
                "gt_boxes": pr["n_gt"],
                "status": "ok",
            }
        )
        for row in recall_by_size(gt_boxes, dets, conf, args.iou):
            size_rows.append({"model": name, **row})

    ok = [s for s in summary if s.get("status") == "ok"]
    od = out_dir(settings)
    charts = []
    if ok:
        bar_chart(
            od / "compare_detectors.png",
            [s["model"] for s in ok],
            {
                "AP50": [s["ap50"] for s in ok],
                "Точность": [s["precision"] for s in ok],
                "Полнота": [s["recall"] for s in ok],
            },
            "Детекторы людей (точность и полнота — при рабочем пороге)",
            "доля",
        )
        line_chart(
            od / "compare_detectors_pr.png",
            {m: ([p["recall"] for p in c], [p["precision"] for p in c]) for m, c in curves.items()},
            "Точность — полнота по всем порогам уверенности",
            "полнота (доля найденных людей)",
            "точность (доля верных рамок)",
        )
        charts = ["compare_detectors.png", "compare_detectors_pr.png"]
    cols = [
        ("model", "Модель"),
        ("ap50", "AP50"),
        ("ap50_ci", "AP50, 95 % интервал"),
        ("best_f1", "Лучший F1"),
        ("best_f1_confidence", "Порог лучшего F1"),
        ("confidence", "Рабочий порог"),
        ("precision", "Точность"),
        ("precision_ci", "Точность, 95 % интервал"),
        ("recall", "Полнота"),
        ("recall_ci", "Полнота, 95 % интервал"),
        ("detect_ms", "Детекция, мс/кадр"),
    ]
    size_cols = [
        ("model", "Модель"),
        ("size", "Высота человека"),
        ("n", "N"),
        ("recall", "Полнота"),
    ]
    save_result(
        settings,
        "compare_detectors",
        {
            "status": "ok" if ok else "no_models",
            "summary": summary,
            "by_size": size_rows,
            "pr_curves": curves,
            "params": {
                "models": models,
                "min_confidence": args.min_confidence,
                "iou_threshold": args.iou,
                "process_fps": settings.video.process_fps,
                "bootstrap": args.boot,
            },
            "markdown": {
                "experiment_8": markdown_table(ok, cols),
                "by_size": markdown_table(size_rows, size_cols),
            },
            "charts": charts,
        },
        videos,
    )
    print(markdown_table(ok, cols), end="\n\n")
    print(markdown_table(size_rows, size_cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
