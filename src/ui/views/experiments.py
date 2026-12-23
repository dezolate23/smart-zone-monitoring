"""Раздел «Эксперименты»: распознавание лиц (методы, сравнение моделей, журнал и графики),
вход в опасную зону (описание метода и настройка параметров) и запуск всех бенчмарков."""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import streamlit as st

from src.core.services import AppContext
from src.core.settings import PROJECT_ROOT, resolve_path
from src.ui.views import exp_faces, exp_plan, exp_zones
from src.ui.views.common import page_header

BENCHMARKS = {
    "compare_zones": ("Эксп. 1 и 5 — методы проверки зоны и пороги времени", "--thresholds 1,3,5"),
    "compare_trackers": ("Эксп. 2 — ByteTrack vs BoT-SORT", "--full-pipeline"),
    "compare_faces": (
        "Эксп. 3 — модели распознавания лиц",
        "--faces-videos data/annotations/faces_videos.yaml",
    ),
    "compare_strategies": ("Эксп. 4 — стратегии распознавания", ""),
    "test_robustness": ("Эксп. 6 — отказоустойчивость", ""),
    "test_scalability": ("Эксп. 7 — масштабирование", ""),
    "compare_detectors": ("Эксп. 8 — детекторы людей (AP50, полнота по размеру)", ""),
}
# дополнительные таблицы в результатах: ключ JSON → заголовок
EXTRA_TABLES = {
    "quality": "Зависимость от качества лица",
    "roc": "ROC: EER и доля узнанных при заданной доле «чужих» (TAR при FAR)",
    "open_set": "Поиск 1:N: FPIR и FNIR с 95 % интервалами",
    "decisions": "Исходы по правилам системы (порог, отрыв, полоса неопределённости)",
    "mcnemar": "Парный тест Макнемара: значима ли разница между моделями",
    "by_size": "Полнота детекции по высоте человека в кадре",
    "status_confusion": "Путаница статусов допуска: эталон × ответ системы",
}


def render(ctx: AppContext) -> None:
    page_header(
        "Эксперименты",
        "Исследовательские замеры для аналитика: какие методы распознавания лиц и определения "
        "входа в зону используются, по каким показателям они оцениваются и какой работает лучше "
        "на ваших записях. Здесь же настраиваются параметры определения входа в зону.",
    )
    t_plan, t_methods, t_compare, t_zone, t_all = st.tabs(
        [
            "План, результаты и отчёт",
            "Распознавание лиц: методы",
            "Распознавание лиц: сравнение",
            "Вход в зону",
            "Все эксперименты",
        ]
    )
    with t_plan:
        exp_plan.render(ctx)
    with t_methods:
        exp_faces.render_methods(ctx)
    with t_compare:
        exp_faces.render_run(ctx)
        st.divider()
        exp_faces.render_results(ctx)
    with t_zone:
        exp_zones.render(ctx)
    with t_all:
        _render_all(ctx)


def _render_all(ctx: AppContext) -> None:
    bench_dir = resolve_path(ctx.settings.benchmark.output_dir)
    st.caption(f"Манифест данных: `{ctx.settings.benchmark.manifest}` · результаты: `{bench_dir}`")
    st.info(
        "Метрики считаются только на размеченных данных. Демонстрационный синтетический набор "
        "(`python scripts/make_demo_data.py`) помечается как **demo** и годится лишь для проверки механизма."
    )

    with st.form("bench_form"):
        name = st.selectbox("Эксперимент", list(BENCHMARKS), format_func=lambda k: BENCHMARKS[k][0])
        extra = st.text_input(
            "Дополнительные аргументы",
            value="",
            placeholder="например: --max-seconds 60 --videos demo_basic",
        )
        run = st.form_submit_button("▶ Запустить", type="primary")
    if run:
        default_args = BENCHMARKS[name][1].split()
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "benchmarks" / f"{name}.py"),
            *default_args,
            *extra.split(),
        ]
        with st.spinner(f"Выполняется {name}… (может занять несколько минут)"):
            proc = subprocess.run(
                cmd,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        (st.success if proc.returncode == 0 else st.error)(f"Код завершения: {proc.returncode}")
        with st.expander("Вывод", expanded=proc.returncode != 0):
            st.code((proc.stdout + "\n" + proc.stderr)[-8000:])
    if st.button("📝 Сформировать сводный отчёт docs/results.md"):
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "benchmarks" / "report.py")],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        (st.success if proc.returncode == 0 else st.error)(proc.stdout or proc.stderr)

    st.divider()
    st.subheader("Результаты")
    files = (
        sorted(p for p in bench_dir.glob("*.json") if p.name != "face_thresholds.json")
        if bench_dir.exists()
        else []
    )
    if not files:
        st.info("Результатов пока нет.")
        return
    for p in files:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        kind = data.get("data_kind", "?")
        with st.expander(
            f"{p.stem} · данные: {kind} · статус: {data.get('status')} · {data.get('created_at', '')[:19]}",
            expanded=False,
        ):
            if data.get("warning"):
                st.warning(data["warning"])
            if isinstance(data.get("summary"), list) and data["summary"]:
                st.dataframe(
                    pd.DataFrame(data["summary"]).drop(columns=["stage_ms"], errors="ignore"),
                    width="stretch",
                    hide_index=True,
                )
            for key, title in EXTRA_TABLES.items():
                if isinstance(data.get(key), list) and data[key]:
                    st.markdown(f"**{title}**")
                    table = (data.get("markdown") or {}).get(key)
                    if table:  # таблица с русскими заголовками, как в отчёте
                        st.markdown(table)
                    else:
                        st.dataframe(pd.DataFrame(data[key]), width="stretch", hide_index=True)
            for chart in data.get("charts", []):
                if (bench_dir / chart).exists():
                    st.image(str(bench_dir / chart))
            st.download_button(
                "⬇ JSON", p.read_bytes(), p.name, "application/json", key=f"dl_{p.stem}"
            )
