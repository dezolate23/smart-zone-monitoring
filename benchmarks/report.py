"""Сводный отчёт по результатам экспериментов → docs/results.md (таблицы и графики из outputs/benchmarks).

python benchmarks/report.py
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.settings import load_settings, resolve_path  # noqa: E402

SECTIONS = [
    ("compare_zones", "experiment_1", "Эксперимент 1. Методы определения входа в зону"),
    ("compare_trackers", "experiment_2", "Эксперимент 2. Трекинг: ByteTrack vs BoT-SORT"),
    ("compare_faces", "experiment_3", "Эксперимент 3. Модели распознавания лиц"),
    ("compare_faces", "quality", "Эксперимент 3б. Зависимость точности от качества лица"),
    ("compare_faces", "roc", "Эксперимент 3в. ROC: EER и TAR при заданном FAR"),
    ("compare_faces", "open_set", "Эксперимент 3г. Поиск 1:N: FPIR и FNIR с 95 % интервалами"),
    ("compare_faces", "decisions", "Эксперимент 3д. Исходы по правилам системы"),
    ("compare_faces", "mcnemar", "Эксперимент 3е. Тест Макнемара между моделями"),
    ("compare_strategies", "experiment_4", "Эксперимент 4. Стратегии распознавания"),
    ("compare_strategies", "status_confusion", "Эксперимент 4б. Путаница статусов допуска"),
    ("compare_zones", "experiment_5", "Эксперимент 5. Влияние порога времени (1/3/5 с)"),
    ("test_robustness", "experiment_6", "Эксперимент 6. Отказоустойчивость"),
    ("test_scalability", "experiment_7", "Эксперимент 7. Масштабирование"),
    ("compare_detectors", "experiment_8", "Эксперимент 8. Детекторы людей"),
    ("compare_detectors", "by_size", "Эксперимент 8б. Полнота детекции по высоте человека"),
]


def main() -> int:
    settings = load_settings()
    bench = resolve_path(settings.benchmark.output_dir)
    docs = ROOT / "docs"
    img_dir = docs / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for p in bench.glob("*.json"):
        if p.name == "face_thresholds.json":
            continue
        try:
            results[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
    lines = [
        "# Результаты экспериментов",
        "",
        f"_Сформировано автоматически `benchmarks/report.py`: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC._",
        "",
        "> Значения ниже рассчитаны скриптами из каталога `benchmarks/` на указанных данных. "
        "Если данные помечены **demo**, это синтетический набор: цифры подтверждают только работоспособность "
        "механизма оценки и НЕ являются характеристиками качества алгоритмов.",
        "",
    ]
    used_charts = set()
    for name, key, title in SECTIONS:
        lines += [f"## {title}", ""]
        r = results.get(name)
        if r is None:
            lines += ["Эксперимент ещё не запускался.", ""]
            continue
        if r.get("status") != "ok":
            lines += [f"Статус: `{r.get('status')}` — нет данных для расчёта.", ""]
            continue
        env = r.get("environment", {})
        lines.append(
            f"Данные: **{r.get('data_kind')}** · видео: {', '.join(v['id'] for v in r.get('videos', [])) or '—'} "
            f"· seed {r.get('seed')} · {r.get('created_at', '')[:19]}"
        )
        lines.append(
            f"Среда: CPU {env.get('cpu')}, RAM {env.get('ram_gb')} ГБ, GPU {env.get('gpu', 'нет')}, "
            f"torch {env.get('torch')}, ultralytics {env.get('ultralytics')}, onnxruntime {env.get('onnxruntime')}"
        )
        lines.append("")
        if r.get("warning"):
            lines += [f"> ⚠️ {r['warning']}", ""]
        lines += [r.get("markdown", {}).get(key, "—"), ""]
        for chart in r.get("charts", []):
            if chart in used_charts:
                continue
            src = bench / chart
            if src.exists():
                shutil.copy(src, img_dir / chart)
                lines += [f"![{chart}](img/{chart})", ""]
                used_charts.add(chart)
    (docs / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт: {docs / 'results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
