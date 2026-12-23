"""Эксперимент 3: сравнение моделей распознавания лиц.

Модели: SFace, AuraFace, Intel 0095 (коммерчески чистые), ArcFace R50 и MobileFaceNet (эталоны,
только для исследований), dlib (если установлен). Детектор лиц один для всех — YuNet.

Показатели (описания — src/recognition/face_models_info.py, FACE_METRICS): Rank-1, FAR/FRR при
подобранном пороге, ROC и EER, TAR при FAR 0,1 % / 1 % / 10 %, разделимость d′, FPIR/FNIR
(поиск 1:N по NIST FRVT) с 95 % интервалами, исходы по правилам системы, устойчивость к низкому
разрешению, размытию и темноте, кривая «ошибка — отказ», время на лицо, размер файла, парный тест
Макнемара. Итоговые показатели каждой модели пишутся в журнал экспериментов (таблица
experiment_metrics) — по нему раздел «Эксперименты» строит графики и динамику между запусками.

Данные (см. benchmarks/face_data.py):
    фото:  data/faces_eval/<person_id>/*.jpg                       (--dataset)
    видео: data/annotations/faces_videos.yaml — кто на какой записи (--faces-videos)
Используйте ТОЛЬКО правомерно полученные изображения (согласия сотрудников или открытый набор с
подходящей лицензией). Порог подбирается на валидационной половине проб (FAR ≤ --target-far),
показатели считаются на тестовой.

python benchmarks/compare_faces.py --faces-videos data/annotations/faces_videos.yaml
python benchmarks/compare_faces.py --dataset data/faces_eval [--models sface,auraface] [--save-thresholds]
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.common import (
    bar_chart,
    base_parser,
    line_chart,
    logger,
    markdown_table,
    out_dir,
    save_result,
    setup,
)
from benchmarks.face_data import FaceSet, from_photos, from_videos
from benchmarks.metrics import (
    DECISION_OUTCOMES,
    bootstrap_ci,
    decision_outcomes,
    error_reject_curve,
    genuine_impostor,
    identification_metrics,
    mcnemar,
    open_set_rates,
    roc_curve,
    select_threshold,
)
from src.core.settings import resolve_path
from src.detection.person_detector import ModelLoadError
from src.recognition.face_detector import FaceDetector, assess_quality
from src.recognition.face_models_info import FACE_MODEL_INFO
from src.recognition.face_recognizer import (
    FACE_MODELS,
    PROVISIONAL_THRESHOLDS,
    create_embedder,
    model_path,
)


def _face_width(face) -> float:
    return max(1.0, float(face.bbox[2] - face.bbox[0]))


# Искажения соразмерны лицу: на кадре камеры лицо часто 30–60 px, и фиксированное размытие или
# уменьшение уничтожило бы его целиком. Лицо и его точки берутся из исходного кадра (размер
# кадра не меняется), поэтому проверяется устойчивость модели, а не детектора.
DEGRADATIONS = {
    "исходное": lambda im, face: im,
    "размытие (σ = ширина лица / 32)": lambda im, face: cv2.GaussianBlur(
        im, (0, 0), max(0.5, _face_width(face) / 32)
    ),
    "низкое разрешение (×0,5)": lambda im, face: cv2.resize(
        cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
        (im.shape[1], im.shape[0]),
    ),
    "темнота (γ = 2,5)": lambda im, face: np.clip(255 * (im / 255.0) ** 2.5, 0, 255).astype(
        np.uint8
    ),
}
# искажение → ключ показателя в журнале
DEGRADATION_KEYS = {
    "размытие (σ = ширина лица / 32)": "rank1_blur",
    "низкое разрешение (×0,5)": "rank1_low_res",
    "темнота (γ = 2,5)": "rank1_dark",
}


def probe_correct(true, cands, threshold: float, higher: bool) -> bool:
    """Верен ли ответ системы по пробе: сотрудник найден первым и прошёл порог; посторонний —
    не прошёл порог ни с кем."""
    passed = bool(cands) and (cands[0][1] >= threshold if higher else cands[0][1] <= threshold)
    if true is None:
        return not passed
    return passed and cands[0][0] == true


def fmt_ci(ci) -> str | None:
    return None if ci is None else f"{ci[0]:.3f}–{ci[1]:.3f}"


def d_prime(genuine: np.ndarray, impostor: np.ndarray) -> float | None:
    """Разделимость d′: расстояние между средними «свой» и «чужой» в единицах их разброса."""
    if len(genuine) < 2 or len(impostor) < 2:
        return None
    spread = np.sqrt((np.var(genuine) + np.var(impostor)) / 2)
    return None if spread <= 0 else float((np.mean(genuine) - np.mean(impostor)) / spread)


def model_size_mb(name: str, rs) -> float | None:
    """Размер файлов модели (у OpenVINO — .xml и .bin)."""
    path = resolve_path(model_path(name, rs))
    if path is None or not path.exists():
        return None
    files = [path] + ([path.with_suffix(".bin")] if path.suffix == ".xml" else [])
    return round(sum(f.stat().st_size for f in files if f.exists()) / 2**20, 1)


def load_faces(args, settings, detector) -> FaceSet | None:
    if args.faces_videos:
        spec = resolve_path(args.faces_videos)
        if spec is None or not spec.exists():
            logger.error("Файл со списком видео не найден: %s", spec)
            return None
        return from_videos(
            spec,
            settings,
            detector,
            sample_fps=args.sample_fps,
            enroll_share=args.enroll_share,
            enroll_per_id=args.enroll_per_id or 3,
            include_low_quality=args.include_low_quality,
        )
    dataset = resolve_path(args.dataset)
    if dataset is None or not dataset.exists() or not any(p.is_dir() for p in dataset.iterdir()):
        logger.error("Набор лиц не найден: %s (структура: <id>/<фото>.jpg)", dataset)
        return None
    return from_photos(
        dataset, detector, args.gallery_fraction, args.enroll_per_id or 1, settings.benchmark.seed
    )


def main() -> int:
    ap = base_parser(__doc__)
    ap.add_argument("--dataset", default="data/faces_eval")
    ap.add_argument(
        "--faces-videos",
        default=None,
        help="YAML со списком видео и личностей (вместо каталога с фото)",
    )
    ap.add_argument("--models", default=",".join(FACE_MODELS))
    ap.add_argument("--gallery-fraction", type=float, default=0.7)
    ap.add_argument("--enroll-per-id", type=int, default=None, help="шаблонов на личность")
    ap.add_argument("--sample-fps", type=float, default=5.0, help="кадров в секунду из видео")
    ap.add_argument("--enroll-share", type=float, default=0.4, help="доля записи для шаблонов")
    ap.add_argument("--include-low-quality", action="store_true")
    ap.add_argument("--target-far", type=float, default=0.01)
    ap.add_argument("--max-probes", type=int, default=3000)
    ap.add_argument("--no-journal", action="store_true", help="Не писать итоги в журнал")
    ap.add_argument(
        "--save-thresholds", action="store_true", help="Записать подобранные пороги для системы"
    )
    args = ap.parse_args()
    settings, _ = setup(args)
    rs = settings.recognition
    seed = settings.benchmark.seed
    detector = FaceDetector(rs.face_detector_model, rs.face_detector_confidence)
    t_load = time.perf_counter()
    fs = load_faces(args, settings, detector)
    source = args.faces_videos or args.dataset
    if fs is None or not fs.enroll or not fs.probes:
        if fs is not None:
            logger.error("Недостаточно данных: нужны сотрудники с лицами в начале и в конце записи")
        save_result(settings, "compare_faces", {"status": "no_data", "dataset": str(source)}, [])
        return 1
    logger.info(
        "Набор лиц: %d личностей, %d в галерее, %d проб (%.0f с)",
        fs.info.get("identities"),
        len(fs.enroll),
        len(fs.probes),
        time.perf_counter() - t_load,
    )
    probes = list(fs.probes)
    random.Random(seed).shuffle(probes)
    probes = probes[: args.max_probes]
    loaded = fs.samples
    half = len(probes) // 2
    val_idx, test_idx = set(range(half)), set(range(half, len(probes)))

    summary, quality_rows, curves, thresholds_out = [], [], {}, {}
    roc_rows, open_rows, decision_rows, roc_curves, erc_curves, correct_by_model = (
        [],
        [],
        [],
        {},
        {},
        {},
    )
    score_hist: dict[str, dict[str, list[float]]] = {}
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        info = FACE_MODEL_INFO.get(model)
        try:
            emb = create_embedder(model, rs)
        except (ModelLoadError, ValueError) as exc:
            logger.warning("Модель %s пропущена: %s", model, exc)
            summary.append({"model": model, "status": f"unavailable: {exc}"})
            continue
        higher = emb.score_type == "cosine_similarity"
        times: list[float] = []

        def embed(img, face, _emb=emb, _times=times):
            t0 = time.perf_counter()
            v = _emb.embed(img, face)
            _times.append((time.perf_counter() - t0) * 1000)
            return v

        gallery = {}
        for pid, keys in fs.enroll.items():
            vecs = [embed(*loaded[k]) for k in keys if k in loaded and loaded[k][1] is not None]
            if vecs:
                gallery[pid] = np.stack(vecs)

        def candidates(vec, _emb=emb, _g=gallery, _h=higher):
            sc = [
                (
                    pid,
                    (
                        max(_emb.compare(vec, t) for t in tpl)
                        if _h
                        else min(_emb.compare(vec, t) for t in tpl)
                    ),
                )
                for pid, tpl in _g.items()
            ]
            return sorted(sc, key=lambda x: x[1], reverse=_h)

        scored, qualities = [], []
        for pid, key in probes:
            img, face = loaded.get(key, (None, None))
            true = pid if pid in gallery else None
            if img is None or face is None:
                scored.append((true, []))
                qualities.append(None)
                continue
            scored.append((true, candidates(embed(img, face))))
            qualities.append(assess_quality(img, face, rs).score)
        val = [scored[i] for i in sorted(val_idx)]
        test = [scored[i] for i in sorted(test_idx)]
        thr, curve = select_threshold(val, higher, args.target_far)
        m_test = identification_metrics(test, thr, higher)
        prov_thr = PROVISIONAL_THRESHOLDS.get(model, thr)
        m_prov = identification_metrics(test, prov_thr, higher)
        curves[model] = curve

        # ROC: «свои» и «чужие» сходства на тестовой части
        gen, imp = genuine_impostor(test, higher)
        score_hist[model] = {
            "genuine": [round(float(v), 4) for v in gen],
            "impostor": [round(float(v), 4) for v in imp],
        }
        dprime = d_prime(gen, imp)
        roc = roc_curve(gen, imp)
        roc_curves[model] = roc.pop("curve")
        if roc["eer_threshold"] is not None and not higher:
            roc["eer_threshold"] = -roc["eer_threshold"]  # обратно в расстояние
        roc_rows.append(
            {
                "model": model,
                "eer": roc["eer"],
                "eer_threshold": roc["eer_threshold"],
                "auc": roc["auc"],
                "d_prime": dprime,
                **{f"tar@{k}": v for k, v in roc["tar_at_far"].items()},
                "genuine_pairs": len(gen),
                "impostor_pairs": len(imp),
            }
        )
        # FPIR/FNIR с 95 % интервалами при подобранном и временном пороге
        open_at_thr = {}
        for label, t in (("подобранный", thr), ("временный", prov_thr)):
            r = open_set_rates(test, t, higher)
            if label == "подобранный":
                open_at_thr = r
            open_rows.append(
                {
                    "model": model,
                    "threshold_kind": label,
                    "threshold": round(t, 4),
                    "fpir": r["fpir"],
                    "fpir_ci": fmt_ci(
                        bootstrap_ci(
                            [p for p in test if p[0] is None],
                            lambda s, _t=t, _h=higher: open_set_rates(s, _t, _h)["fpir"],
                            seed=seed,
                        )
                    ),
                    "fnir": r["fnir"],
                    "fnir_ci": fmt_ci(
                        bootstrap_ci(
                            [p for p in test if p[0] is not None],
                            lambda s, _t=t, _h=higher: open_set_rates(s, _t, _h)["fnir"],
                            seed=seed,
                        )
                    ),
                    "mated": r["mated"],
                    "non_mated": r["non_mated"],
                }
            )
        # исходы по правилам системы: порог + отрыв от второго + полоса неопределённости
        dec = decision_outcomes(test, thr, rs.match_margin, rs.uncertainty_band, higher)
        for kind, counts in dec.items():
            decision_rows.append({"model": model, "kind": kind, **counts})
        # кривая «ошибка — отказ»: помогает ли отсев лиц плохого качества
        test_list = sorted(test_idx)
        correct = [probe_correct(t, c, thr, higher) for t, c in test]
        correct_by_model[model] = correct
        qe = [
            (qualities[i], not ok)
            for i, ok, (t, _) in zip(test_list, correct, test, strict=True)
            if qualities[i] is not None and t is not None
        ]
        erc_curves[model] = error_reject_curve([q for q, _ in qe], [e for _, e in qe])
        rank1_ci = bootstrap_ci(
            [p for p in test if p[0] is not None],
            lambda s: float(np.mean([bool(c) and c[0][0] == t for t, c in s])),
            seed=seed,
        )
        # зависимость от качества: бины по оценке качества и искусственные искажения
        for name, lo, hi in (("низкое", 0, 0.5), ("среднее", 0.5, 0.75), ("высокое", 0.75, 1.01)):
            sub = [
                test[k]
                for k, i in enumerate(sorted(test_idx))
                if qualities[i] is not None and lo <= qualities[i] < hi
            ]
            if sub:
                mm = identification_metrics(sub, thr, higher)
                quality_rows.append(
                    {
                        "model": model,
                        "factor": f"качество {name}",
                        "n": len(sub),
                        "rank1": mm.rank1,
                        "frr": mm.frr,
                        "far": mm.far,
                    }
                )
        genuine_test = [
            (probes[i][0], probes[i][1]) for i in sorted(test_idx) if probes[i][0] in gallery
        ][:300]
        degraded = {}
        for dname, fn in DEGRADATIONS.items():
            res = []
            for pid, key in genuine_test:
                img, face = loaded.get(key, (None, None))
                if img is None or face is None:
                    continue
                try:
                    res.append((pid, candidates(embed(fn(img, face), face))))
                except (ValueError, cv2.error):
                    res.append((pid, []))
            if res:
                mm = identification_metrics(res, thr, higher)
                degraded[dname] = mm.rank1
                quality_rows.append(
                    {
                        "model": model,
                        "factor": dname,
                        "n": len(res),
                        "rank1": mm.rank1,
                        "frr": mm.frr,
                        "far": None,
                    }
                )
        tar = roc["tar_at_far"]
        summary.append(
            {
                "model": model,
                "title": info.title if info else model,
                "commercial": info.commercial if info else None,
                "score_type": emb.score_type,
                "vector": info.vector if info else None,
                "threshold": round(thr, 4),
                "rank1": m_test.rank1,
                "rank1_ci": fmt_ci(rank1_ci),
                "far": m_test.far,
                "frr": m_test.frr,
                "eer": roc["eer"],
                "auc": roc["auc"],
                "d_prime": dprime,
                "tar_far01": tar.get("0.001"),
                "tar_far1": tar.get("0.01"),
                "tar_far10": tar.get("0.1"),
                "fpir": open_at_thr.get("fpir"),
                "fnir": open_at_thr.get("fnir"),
                **{DEGRADATION_KEYS[k]: v for k, v in degraded.items() if k in DEGRADATION_KEYS},
                "far_provisional": m_prov.far,
                "frr_provisional": m_prov.frr,
                "embed_ms": round(float(np.mean(times)), 2) if times else None,
                "size_mb": model_size_mb(model, rs),
                "genuine": m_test.genuine_probes,
                "impostor": m_test.impostor_probes,
                "status": "ok",
            }
        )
        thresholds_out[model] = {
            "threshold": round(thr, 4),
            "score_type": emb.score_type,
            "target_far": args.target_far,
            "validation_probes": len(val),
            "dataset": str(source),
        }
    ok = [r for r in summary if r.get("status") == "ok"]
    od = out_dir(settings)
    if ok:
        bar_chart(
            od / "compare_faces.png",
            [r["model"] for r in ok],
            {
                "Rank-1": [r["rank1"] for r in ok],
                "TAR при FAR 1 %": [r["tar_far1"] for r in ok],
                "EER": [r["eer"] for r in ok],
            },
            f"Модели распознавания (порог при FAR ≤ {args.target_far:g})",
            "доля",
        )
        line_chart(
            od / "compare_faces_roc.png",
            {m: ([p["far"] for p in c], [p["tar"] for p in c]) for m, c in roc_curves.items()},
            "ROC: доля узнанных сотрудников при доле принятых «чужих»",
            "FAR (доля «чужих» выше порога), логарифмическая шкала",
            "TAR (доля «своих» выше порога)",
            xlog=True,
        )
        line_chart(
            od / "compare_faces_erc.png",
            {
                m: ([p["rejected"] for p in c], [p["error_rate"] for p in c])
                for m, c in erc_curves.items()
            },
            "Ошибка — отказ: отсев лиц низкого качества",
            "доля отброшенных лиц с самым низким качеством",
            "доля ошибок на оставшихся",
        )
    # парный тест Макнемара: одни и те же тестовые пробы у всех моделей
    names = list(correct_by_model)
    mcnemar_rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            r = mcnemar(correct_by_model[a], correct_by_model[b])
            mcnemar_rows.append(
                {
                    "pair": f"{a} — {b}",
                    "a": a,
                    "b": b,
                    "only_a": r["only_a_correct"],
                    "only_b": r["only_b_correct"],
                    "p_value": r["p_value"],
                    "verdict": "разница значима" if r["p_value"] < 0.05 else "разница не доказана",
                }
            )
    cols = [
        ("model", "Модель"),
        ("threshold", "Порог"),
        ("tar_far1", "TAR при FAR 1 %"),
        ("eer", "EER"),
        ("d_prime", "d′"),
        ("rank1", "Rank-1"),
        ("rank1_ci", "Rank-1, 95 % интервал"),
        ("far", "FAR"),
        ("frr", "FRR"),
        ("embed_ms", "Время на лицо, мс"),
        ("size_mb", "Файл, МБ"),
    ]
    roc_cols = [
        ("model", "Модель"),
        ("eer", "EER"),
        ("eer_threshold", "Порог EER"),
        ("auc", "Площадь под ROC"),
        ("d_prime", "d′"),
        ("tar@0.001", "TAR при FAR 0,1 %"),
        ("tar@0.01", "TAR при FAR 1 %"),
        ("tar@0.1", "TAR при FAR 10 %"),
    ]
    open_cols = [
        ("model", "Модель"),
        ("threshold_kind", "Порог"),
        ("threshold", "Значение"),
        ("fpir", "FPIR"),
        ("fpir_ci", "FPIR, 95 % интервал"),
        ("fnir", "FNIR"),
        ("fnir_ci", "FNIR, 95 % интервал"),
    ]
    decision_cols = [("model", "Модель"), ("kind", "Кто на фото")] + [
        (o, o.capitalize()) for o in DECISION_OUTCOMES
    ]
    mcnemar_cols = [
        ("pair", "Модели A — B"),
        ("only_a", "Права только A"),
        ("only_b", "Права только B"),
        ("p_value", "p"),
        ("verdict", "Вывод"),
    ]
    qcols = [
        ("model", "Модель"),
        ("factor", "Условие"),
        ("n", "N"),
        ("rank1", "Rank-1"),
        ("frr", "FRR"),
    ]
    if args.save_thresholds and thresholds_out:
        path = resolve_path(rs.thresholds_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"thresholds": thresholds_out}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Пороги записаны: %s", path)
    data_kind = "real" if fs.kind == "video" else "photos"
    params = {
        "source": fs.kind,
        "dataset": str(source),
        **fs.info,
        "probes": len(probes),
        "target_far": args.target_far,
        "detector": rs.face_detector_model,
        "match_margin": rs.match_margin,
        "uncertainty_band": rs.uncertainty_band,
        "seed": seed,
    }
    run_id = None
    if not args.no_journal:
        from src.storage.database import Database
        from src.storage.experiment_journal import record_metrics

        journal = [
            {
                **{k: v for k, v in r.items() if k not in ("model", "status")},
                "method": r["model"],
                "status": r.get("status", "ok"),
            }
            for r in summary
        ]
        run_id = record_metrics(
            Database.from_settings(settings),
            "compare_faces",
            journal,
            dataset=str(source),
            data_kind=data_kind,
            params=params,
        )
        logger.info("Итоги записаны в журнал экспериментов, запуск %s", run_id)
    save_result(
        settings,
        "compare_faces",
        {
            "status": "ok" if ok else "no_models",
            "data_kind": data_kind,
            "journal_run_id": run_id,
            "summary": summary,
            "quality": quality_rows,
            "far_frr_curves": curves,
            "roc": roc_rows,
            "roc_curves": roc_curves,
            "score_hist": score_hist,
            "open_set": open_rows,
            "decisions": decision_rows,
            "error_reject": erc_curves,
            "mcnemar": mcnemar_rows,
            "params": params,
            "markdown": {
                "experiment_3": markdown_table(ok, cols),
                "roc": markdown_table(roc_rows, roc_cols),
                "open_set": markdown_table(open_rows, open_cols),
                "decisions": markdown_table(decision_rows, decision_cols),
                "mcnemar": markdown_table(mcnemar_rows, mcnemar_cols),
                "quality": markdown_table(quality_rows, qcols),
            },
            "charts": ["compare_faces.png", "compare_faces_roc.png", "compare_faces_erc.png"]
            if ok
            else [],
        },
        [],
    )
    for table in (
        markdown_table(ok, cols),
        markdown_table(roc_rows, roc_cols),
        markdown_table(open_rows, open_cols),
        markdown_table(decision_rows, decision_cols),
        markdown_table(mcnemar_rows, mcnemar_cols),
        markdown_table(quality_rows, qcols),
    ):
        print(table, end="\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
