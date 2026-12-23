"""«Эксперименты» → распознавание лиц: описание моделей и показателей, запуск сравнения,
журнал результатов и графики, по которым видно, какая модель лучше."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from src.core.services import AppContext
from src.core.settings import PROJECT_ROOT, resolve_path
from src.recognition.face_models_info import (
    FACE_METRICS,
    FACE_MODEL_INFO,
    METRIC_BY_KEY,
    PIPELINE_STEPS,
)
from src.recognition.face_recognizer import FACE_MODELS, model_path
from src.storage.experiment_journal import delete_run, journal_rows
from src.ui.views.common import MODELS_RU, info_table, keep_hyphenated, local_datetime

EXPERIMENT = "compare_faces"
VIDEOS_SPEC = "data/annotations/faces_videos.yaml"
PHOTOS_DIR = "data/faces_eval"
TEXT = "#000000"
COLORS = {"Коммерция разрешена": "#1E5BB8", "Только исследования": "#E8A200"}
# доли, которые показываются в процентах
SHARE_KEYS = {
    "tar_far1",
    "tar_far01",
    "tar_far10",
    "eer",
    "auc",
    "rank1",
    "fnir",
    "fpir",
    "far",
    "frr",
    "rank1_low_res",
    "rank1_blur",
    "rank1_dark",
}
MIN_GENUINE = 100  # меньше проб сотрудников — выводы предварительные


# ---------------------------------------------------------------- форматирование
def fmt(key: str, value: Any) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "—"
    if key in SHARE_KEYS:
        return f"{100 * float(value):.1f} %".replace(".", ",")
    if key == "d_prime":
        return f"{float(value):.2f}".replace(".", ",")
    if key in ("embed_ms", "size_mb"):
        return f"{float(value):.1f}".replace(".", ",")
    return str(value)


def model_title(key: str) -> str:
    info = FACE_MODEL_INFO.get(key)
    return info.title if info else MODELS_RU.get(key, key)


# короткие названия — для подписей на графиках
SHORT = {
    "sface": "SFace",
    "auraface": "AuraFace",
    "intel0095": "Intel 0095",
    "arcface": "ArcFace R50",
    "mobilefacenet": "MobileFaceNet",
    "dlib": "dlib",
}


def short_title(key: str) -> str:
    return SHORT.get(key, key)


def _people(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} сотрудник"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} сотрудника"
    return f"{n} сотрудников"


def licence_group(key: str) -> str:
    info = FACE_MODEL_INFO.get(key)
    return "Коммерция разрешена" if info is None or info.commercial else "Только исследования"


def model_state(key: str, ctx: AppContext) -> str:
    """Установлена ли модель на этом компьютере."""
    if key == "dlib":
        import importlib.util

        return "установлена" if importlib.util.find_spec("face_recognition") else "не установлена"
    path = resolve_path(model_path(key, ctx.settings.recognition))
    if path is None or not path.exists():
        return "нет файла модели"
    if key == "intel0095":
        import importlib.util

        if importlib.util.find_spec("openvino") is None:
            return "нет пакета openvino"
    files = [path] + ([path.with_suffix(".bin")] if path.suffix == ".xml" else [])
    mb = sum(f.stat().st_size for f in files if f.exists()) / 2**20
    return f"установлена, {mb:.1f} МБ".replace(".", ",")


# ---------------------------------------------------------------- итог
def rank_models(rows: list[dict]) -> list[dict]:
    """Модели запуска от лучшей к худшей: главный показатель — TAR при FAR 1 %, при равенстве —
    меньший EER, большая разделимость d′, меньшее время на лицо."""
    ok = [r for r in rows if r.get("status") == "ok"]

    def key(r):
        def val(k, default):
            v = r.get(k)
            return default if v is None else v

        return (-val("tar_far1", -1), val("eer", 2), -val("d_prime", -99), val("embed_ms", 1e9))

    return sorted(ok, key=key)


def verdict(rows: list[dict]) -> dict[str, Any]:
    """Лучшая модель в целом, лучшая из разрешённых для коммерции, самая быстрая из разрешённых
    и признаки того, что данных мало."""
    ranked = rank_models(rows)
    commercial = [
        r
        for r in ranked
        if FACE_MODEL_INFO.get(r["method"], None) is None or FACE_MODEL_INFO[r["method"]].commercial
    ]
    fastest = min(
        (r for r in commercial if r.get("embed_ms") is not None),
        key=lambda r: r["embed_ms"],
        default=None,
    )
    genuine = max((r.get("genuine") or 0 for r in ranked), default=0)
    impostor = max((r.get("impostor") or 0 for r in ranked), default=0)
    notes = []
    if genuine < MIN_GENUINE:
        notes.append(
            f"проб сотрудников всего {genuine} (нужно не меньше {MIN_GENUINE}) — выводы "
            "предварительные"
        )
    if impostor == 0:
        notes.append(
            "в наборе нет лиц посторонних: доля ошибочно принятых посторонних (FPIR) не "
            "измерена; «чужие» сходства взяты только между сотрудниками"
        )
    people = (rows[0].get("params") or {}).get("gallery_identities") if rows else None
    if people is not None and people < 10:
        notes.append(
            f"в галерее всего {_people(people)} — для надёжного сравнения нужно 10 и больше"
        )
    best = ranked[0] if ranked else None
    bc = commercial[0] if commercial else None
    if best and bc and best is not bc:
        gap = (best.get("tar_far1") or 0) - (bc.get("tar_far1") or 0)
        if gap < 0.02:
            notes.append(
                f"{model_title(best['method'])} (только исследования) и {model_title(bc['method'])} "
                "(коммерция разрешена) узнают сотрудников почти одинаково — разница меньше 2 "
                "процентных пунктов"
            )
    return {
        "ranked": ranked,
        "best": ranked[0] if ranked else None,
        "best_commercial": commercial[0] if commercial else None,
        "fastest_commercial": fastest,
        "notes": notes,
    }


# ---------------------------------------------------------------- описание
def render_methods(ctx: AppContext) -> None:
    st.subheader("Как система распознаёт лицо")
    st.markdown(
        "Сравниваются только модели, которые превращают лицо в вектор признаков. Остальные шаги "
        "у всех моделей одинаковые, поэтому разница в результатах — заслуга самой модели."
    )
    info_table(
        ["Шаг", "Что происходит"], [[f"{i}. {t}", d] for i, (t, d) in enumerate(PIPELINE_STEPS, 1)]
    )

    st.subheader("Модели распознавания")
    rows = []
    for key in FACE_MODELS:
        m = FACE_MODEL_INFO[key]
        rows.append(
            [
                m.title,
                m.architecture,
                f"{m.vector} чисел",
                m.lfw,
                "да" if m.commercial else "нет, только исследования",
                m.role,
                model_state(key, ctx),
            ]
        )
    info_table(
        [
            "Модель",
            "Архитектура",
            "Вектор",
            "LFW по данным авторов",
            "Коммерция",
            "Роль в сравнении",
            "На этом компьютере",
        ],
        rows,
    )
    st.markdown(
        "LFW — набор фотографий знаменитостей; современные модели на нём почти не ошибаются, а на "
        "кадрах камер наблюдения (мелкое лицо, смаз, свет сверху) разница между моделями намного "
        "больше. Поэтому выбор делается только по сравнению на своих записях."
    )
    for key in FACE_MODELS:
        m = FACE_MODEL_INFO[key]
        with st.expander(f"{m.title} — подробно"):
            info_table(
                ["Характеристика", "Значение"],
                [
                    ["Источник", m.source],
                    ["Архитектура", m.architecture],
                    ["Обучение", m.training],
                    ["Вход", m.input],
                    [
                        "Вектор признаков",
                        f"{m.vector} чисел, сравнение по косинусу"
                        if key != "dlib"
                        else f"{m.vector} чисел, евклидово расстояние",
                    ],
                    ["Среда выполнения", m.runtime],
                    [
                        "Точность по данным авторов",
                        f"LFW {m.lfw}; {m.other}" if m.other != "—" else f"LFW {m.lfw}",
                    ],
                    ["Лицензия", m.license],
                    ["Сильные стороны", m.pros],
                    ["Слабые стороны", m.cons],
                ],
            )

    st.subheader("Показатели качества")
    st.markdown(
        "Для системы контроля опасных зон важны две ошибки: **пропуск нарушения** (посторонний "
        "принят за сотрудника с допуском) и **ложная тревога** (сотрудник не узнан). Поэтому "
        "главный показатель — доля узнанных сотрудников при фиксированной доле ошибочно принятых "
        "«чужих» (TAR при FAR 1 %). Остальные показатели объясняют, почему модель выигрывает или "
        "проигрывает. Все значения сохраняются в журнал экспериментов после каждого сравнения."
    )
    info_table(
        ["Показатель", "Что показывает", "Зачем нужен", "Лучше"],
        [[("★ " if m.primary else "") + m.title, m.meaning, m.why, m.better] for m in FACE_METRICS],
    )
    st.markdown(
        "**Как выбирается лучшая модель.** Модели упорядочиваются по TAR при FAR 1 %; при равенстве "
        "— по меньшему EER, затем по большей разделимости d′, затем по скорости. Для работы "
        "выбирается лучшая модель с лицензией, разрешающей коммерцию. Значима ли разница между "
        "двумя моделями, показывает тест Макнемара (p < 0,05). Модели InsightFace остаются в "
        "сравнении как эталон: они показывают, сколько точности теряется из-за лицензионных "
        "ограничений."
    )


# ---------------------------------------------------------------- запуск
def render_run(ctx: AppContext) -> None:
    st.subheader("Запустить сравнение")
    st.markdown(
        "Сравнение берёт записи, на которых известно, кто в кадре: шаблоны сотрудника строятся по "
        "лучшим лицам из начала записи, а проверяется распознавание на лицах из её конца. Лица "
        "ищутся так же, как при обработке видео. Фотографии на диск не сохраняются. Каждый запуск "
        "добавляется в журнал — повторяйте сравнение по мере появления новых записей."
    )
    spec = spec_summary()
    if spec:
        info_table(["Запись", "Метка", "Кто в кадре"], spec)
        st.markdown(
            f"Список записей — файл `{VIDEOS_SPEC}`. Добавляйте записи других сотрудников (с "
            "согласием) и посторонних с видимым лицом: чем больше людей, тем надёжнее вывод."
        )
    available = [k for k in FACE_MODELS if model_state(k, ctx).startswith("установлена")]
    with st.form("faces_compare_form"):
        source = st.radio(
            "Данные",
            ["videos", "photos"],
            format_func={
                "videos": f"Записи камер со списком «кто в кадре» ({VIDEOS_SPEC})",
                "photos": f"Фотографии по папкам сотрудников ({PHOTOS_DIR}/<сотрудник>/*.jpg)",
            }.get,
            horizontal=False,
        )
        models = st.multiselect(
            "Модели", list(FACE_MODELS), default=available, format_func=model_title
        )
        c1, c2, c3 = st.columns(3)
        sample_fps = c1.number_input(
            "Кадров в секунду из видео",
            1.0,
            25.0,
            5.0,
            1.0,
            help="Сколько кадров в секунду записи проверяется на лица",
        )
        enroll = c2.number_input(
            "Шаблонов на сотрудника",
            1,
            10,
            3,
            1,
            help="Сколько лучших по качеству лиц из начала записи становятся шаблонами",
        )
        target_far = c3.selectbox(
            "Допустимая доля «чужих» для порога",
            [0.01, 0.001, 0.1],
            format_func=lambda v: f"{100 * v:g} %".replace(".", ","),
            help="Порог подбирается так, чтобы ошибочно принятых «чужих» было не больше этой доли",
        )
        save_thr = st.checkbox(
            "Записать подобранные пороги для работы системы",
            value=False,
            help="Пороги из этого сравнения начнут использоваться при обработке видео. Делайте это "
            "только на достаточном наборе данных.",
        )
        run = st.form_submit_button("Сравнить модели", type="primary", icon=":material/play_arrow:")
    if not run:
        return
    if not models:
        st.warning("Выберите хотя бы одну модель.")
        return
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "benchmarks" / "compare_faces.py"),
        "--models",
        ",".join(models),
        "--target-far",
        str(target_far),
        "--enroll-per-id",
        str(int(enroll)),
    ]
    if source == "videos":
        cmd += ["--faces-videos", VIDEOS_SPEC, "--sample-fps", str(sample_fps)]
    else:
        cmd += ["--dataset", PHOTOS_DIR]
    if save_thr:
        cmd.append("--save-thresholds")
    with st.spinner("Сравнение моделей… обычно 1–3 минуты"):
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    if proc.returncode == 0:
        st.success("Сравнение выполнено, результаты записаны в журнал.")
    else:
        st.error(
            "Сравнение не выполнено: нет данных или модели не загрузились. Подробности — ниже."
        )
    with st.expander("Вывод программы", expanded=proc.returncode != 0):
        st.code((proc.stdout + "\n" + proc.stderr)[-8000:])


# ---------------------------------------------------------------- результаты
def _runs(rows: list[dict]) -> list[tuple[str, str]]:
    seen: dict[str, str] = {}
    for r in rows:  # новые первыми
        if r["run_id"] in seen:
            continue
        p = r.get("params") or {}
        when = local_datetime(r["created_at"]) or ""
        n = len({x["method"] for x in rows if x["run_id"] == r["run_id"]})
        src = "записи камер" if p.get("source") == "video" else "фотографии"
        seen[r["run_id"]] = (
            f"{when} · {src} · сотрудников {p.get('gallery_identities', '?')} · "
            f"проб {p.get('probes', '?')} · моделей {n}"
        )
    return list(seen.items())


# русская запись чисел на графиках: 95,8 %, 1 000
RU_NUMBERS = {
    "decimal": ",",
    "thousands": " ",
    "grouping": [3],
    "currency": ["", " ₽"],
    "percent": " %",
}


def _chart_config(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(locale={"number": RU_NUMBERS})
        .configure_axis(
            labelColor=TEXT, titleColor=TEXT, labelFontSize=13, titleFontSize=13, labelLimit=320
        )
        .configure_legend(
            labelColor=TEXT,
            titleColor=TEXT,
            labelFontSize=13,
            titleFontSize=13,
            orient="bottom",
            labelLimit=400,
        )
        .configure_title(color=TEXT, fontSize=15, anchor="start")
        .configure_header(labelColor=TEXT, titleColor=TEXT, labelFontSize=13)
        .configure_view(stroke=None)
    )


def _show(chart: alt.Chart) -> None:
    st.altair_chart(_chart_config(chart), width="stretch", theme=None)


def _bar(df: pd.DataFrame, key: str, title: str, share: bool = True) -> alt.Chart:
    m = METRIC_BY_KEY.get(key)
    better = m.better if m else "больше"
    d = df[df[key].notna()].copy()
    d["value"] = d[key].astype(float)
    order = d.sort_values("value", ascending=better != "больше")["Модель"].tolist()
    fmt_ = ".1%" if share else ".2f"
    # запас справа — под подписи значений; деления шкалы долей — не дальше 100 %
    dmax = float(d["value"].max()) * 1.18 or 1.0
    axis = alt.Axis()
    if share:
        step = 0.25 if dmax > 0.6 else 0.1 if dmax > 0.2 else 0.05
        ticks = [round(i * step, 4) for i in range(int(min(dmax, 1.0) / step) + 1)]
        axis = alt.Axis(format=".0%", values=ticks)
    y = alt.Y("Модель:N", sort=order, title=None)
    x = alt.X("value:Q", title=None, axis=axis, scale=alt.Scale(domainMax=dmax, nice=False))
    bars = (
        alt.Chart(d, title=f"{title} ({better} — лучше)")
        .mark_bar()
        .encode(
            y=y,
            x=x,
            color=alt.Color(
                "Лицензия:N",
                scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                legend=None,  # общая подпись цветов — над графиками
            ),
            tooltip=["Модель", alt.Tooltip("value:Q", title=title, format=fmt_)],
        )
    )
    text = (
        alt.Chart(d)
        .mark_text(align="left", dx=4, color=TEXT, fontSize=13)
        .encode(y=y, x=x, text=alt.Text("value:Q", format=fmt_))
    )
    return (bars + text).properties(height=34 * max(1, len(d)) + 40)


def render_results(ctx: AppContext) -> None:
    rows = journal_rows(ctx.db, EXPERIMENT)
    st.subheader("Результаты сравнения")
    if not rows:
        st.info("Сравнений ещё не было. Запустите сравнение выше — результаты появятся здесь.")
        return
    runs = _runs(rows)
    run_id = st.selectbox(
        "Запуск сравнения (журнал)",
        [r for r, _ in runs],
        format_func=dict(runs).get,
        help="Все запуски хранятся в журнале экспериментов; по умолчанию — последний",
    )
    cur = [r for r in rows if r["run_id"] == run_id]
    v = verdict(cur)
    _render_verdict(v)
    _render_run_table(v["ranked"], [r for r in cur if r.get("status") != "ok"])
    if not v["ranked"]:
        return
    df = pd.DataFrame(v["ranked"])
    df["Модель"] = df["method"].map(short_title)
    df["Лицензия"] = df["method"].map(licence_group)

    st.markdown("#### Графики сравнения")
    st.markdown(
        f'<span style="color:{COLORS["Коммерция разрешена"]}; font-weight:700">■</span> '
        "коммерция разрешена &nbsp;&nbsp; "
        f'<span style="color:{COLORS["Только исследования"]}; font-weight:700">■</span> '
        "только исследования (эталон для сравнения)",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        _show(_bar(df, "tar_far1", "Доля узнанных при FAR 1 %"))
    with c2:
        _show(_bar(df, "eer", "Равная ошибка EER"))
    c3, c4 = st.columns(2)
    with c3:
        _show(_bar(df, "d_prime", "Разделимость d′", share=False))
    with c4:
        _show(_bar(df, "rank1", "Rank-1: лучший кандидат верный"))
    _show(_speed_chart(df))
    _show(_robustness_chart(df))
    extra = _json_for_run(ctx, run_id)
    if extra:
        hist = _score_chart(extra, df)
        if hist is not None:
            _show(hist)
        roc = _roc_chart(extra)
        if roc is not None:
            _show(roc)
        mc = extra.get("mcnemar") or []
        if mc:
            st.markdown("**Значима ли разница между моделями (тест Макнемара)**")
            st.markdown(
                "Обе модели проверяются на одних и тех же лицах. «Права только A» — сколько лиц "
                "верно узнала только модель A. Если p меньше 0,05, разница не случайна."
            )
            info_table(
                ["Модель A", "Модель B", "Права только A", "Права только B", "p", "Вывод"],
                [_mcnemar_row(r) for r in mc],
                numeric={2, 3, 4},
            )
    hist_chart = _history_chart(rows)
    if hist_chart is not None:
        st.markdown("#### Как менялись результаты от запуска к запуску")
        _show(hist_chart)
    _render_journal(ctx, rows, run_id)


def _mcnemar_row(r: dict) -> list:
    a, b = r.get("a"), r.get("b")
    if not a:  # запуски до 0.6.0: только «a — b»
        a, _, b = str(r.get("pair", "")).partition(" — ")
    p = r.get("p_value")
    return [
        short_title(a),
        short_title(b),
        r.get("only_a", "—"),
        r.get("only_b", "—"),
        "—" if p is None else f"{p:.3f}".replace(".", ","),
        r.get("verdict", ""),
    ]


def _render_verdict(v: dict) -> None:
    best, bc, fast = v["best"], v["best_commercial"], v["fastest_commercial"]
    if best is None:
        st.warning("В этом запуске ни одна модель не отработала.")
        return
    cards = [
        (
            "Лучшая в целом",
            best,
            f"узнаёт {fmt('tar_far1', best.get('tar_far1'))} сотрудников при FAR 1 %",
        )
    ]
    if bc:
        cards.append(
            (
                "Лучшая для работы (коммерция разрешена)",
                bc,
                f"узнаёт {fmt('tar_far1', bc.get('tar_far1'))} сотрудников при FAR 1 %",
            )
        )
    if fast:
        cards.append(
            (
                "Самая быстрая из разрешённых",
                fast,
                f"{fmt('embed_ms', fast.get('embed_ms'))} мс на одно лицо",
            )
        )
    from html import escape

    for col, (label, r, note) in zip(st.columns(3), cards, strict=False):
        col.markdown(
            f'<div class="szm-card"><div class="l">{escape(label)}</div>'
            f'<div class="v">{escape(short_title(r["method"]))}</div>'
            + (
                f'<div class="n">{keep_hyphenated(escape(model_title(r["method"])))}</div>'
                if model_title(r["method"]) != short_title(r["method"])
                else ""
            )
            + f'<div class="n">{escape(note)}</div></div>',
            unsafe_allow_html=True,
        )
    for n in v["notes"]:
        st.warning(n[0].upper() + n[1:] + ".")


def _render_run_table(ranked: list[dict], failed: list[dict]) -> None:
    keys = [
        "tar_far1",
        "eer",
        "d_prime",
        "rank1",
        "fnir",
        "fpir",
        "rank1_low_res",
        "rank1_blur",
        "rank1_dark",
        "embed_ms",
        "size_mb",
    ]
    rows = [
        [
            i + 1,
            model_title(r["method"]),
            licence_group(r["method"]),
            *[fmt(k, r.get(k)) for k in keys],
        ]
        for i, r in enumerate(ranked)
    ]
    rows += [
        [
            "—",
            model_title(r["method"]),
            licence_group(r["method"]),
            *(["не запускалась"] + ["—"] * (len(keys) - 1)),
        ]
        for r in failed
    ]
    info_table(
        ["Место", "Модель", "Лицензия", *[METRIC_BY_KEY[k].title for k in keys]],
        rows,
        numeric=set(range(3, 3 + len(keys))),
        highlight={0} if ranked else set(),
    )


def _speed_chart(df: pd.DataFrame) -> alt.Chart:
    d = df[df["embed_ms"].notna() & df["tar_far1"].notna()].copy()
    d["size"] = d["size_mb"].fillna(1.0)
    base = alt.Chart(d, title="Точность и скорость: лучше всего — вверху слева").encode(
        x=alt.X(
            "embed_ms:Q",
            title="время на одно лицо, мс (логарифмическая шкала)",
            scale=alt.Scale(type="log"),
        ),
        y=alt.Y("tar_far1:Q", title="доля узнанных при FAR 1 %", axis=alt.Axis(format="%")),
        color=alt.Color(
            "Лицензия:N",
            scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
            legend=alt.Legend(title=None),
        ),
        tooltip=[
            "Модель",
            alt.Tooltip("embed_ms:Q", title="мс на лицо", format=".1f"),
            alt.Tooltip("tar_far1:Q", title="TAR при FAR 1 %", format=".1%"),
            alt.Tooltip("size_mb:Q", title="файл, МБ", format=".1f"),
        ],
    )
    pts = base.mark_circle(opacity=0.85).encode(
        size=alt.Size(
            "size:Q", title="размер файла, МБ", scale=alt.Scale(range=[80, 1400]), legend=None
        )
    )
    # подписи — отдельным слоем без цвета лицензии, иначе текст окрашивается как точка
    labels = (
        alt.Chart(d)
        .mark_text(align="left", dx=16, dy=-14, color=TEXT, fontSize=13)
        .encode(x="embed_ms:Q", y="tar_far1:Q", text="Модель:N")
    )
    return (pts + labels).properties(height=360)


def _robustness_chart(df: pd.DataFrame) -> alt.Chart:
    parts = {
        "rank1": "исходное",
        "rank1_low_res": "низкое разрешение",
        "rank1_blur": "размытие",
        "rank1_dark": "темнота",
    }
    long = df.melt(
        id_vars=["Модель"], value_vars=[k for k in parts if k in df], var_name="k", value_name="v"
    ).dropna()
    long["Условие"] = long["k"].map(parts)
    return (
        alt.Chart(long, title="Устойчивость к условиям съёмки: Rank-1 на искажённых кадрах")
        .mark_bar()
        .encode(
            x=alt.X(
                "Условие:N", sort=list(parts.values()), title=None, axis=alt.Axis(labelAngle=0)
            ),
            xOffset=alt.XOffset("Модель:N"),
            y=alt.Y(
                "v:Q", title="Rank-1", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])
            ),
            color=alt.Color("Модель:N", legend=alt.Legend(title=None)),
            tooltip=["Модель", "Условие", alt.Tooltip("v:Q", title="Rank-1", format=".1%")],
        )
        .properties(height=320)
    )


def _json_for_run(ctx: AppContext, run_id: str) -> dict | None:
    """Подробности последнего запуска (кривые, распределения) — из JSON бенчмарка, если это он."""
    path = resolve_path(ctx.settings.benchmark.output_dir) / "compare_faces.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return data if data.get("journal_run_id") == run_id else None


def _score_chart(extra: dict, df: pd.DataFrame) -> alt.Chart | None:
    rows = []
    for model, d in (extra.get("score_hist") or {}).items():
        for kind, label in (("genuine", "свой (тот же человек)"), ("impostor", "чужой")):
            rows += [
                {"Модель": short_title(model), "Сравнение": label, "s": v} for v in d.get(kind, [])
            ]
    if not rows:
        return None
    d = pd.DataFrame(rows)
    return (
        alt.Chart(
            d,
            title="Распределение сходства «свой» и «чужой»: чем меньше перекрытие, "
            "тем надёжнее порог",
        )
        .mark_bar(opacity=0.75, binSpacing=0)
        .encode(
            x=alt.X("s:Q", bin=alt.Bin(maxbins=30), title="косинусное сходство"),
            y=alt.Y("count():Q", stack=None, title="число пар"),
            color=alt.Color(
                "Сравнение:N",
                scale=alt.Scale(
                    domain=["свой (тот же человек)", "чужой"], range=["#2E7D32", "#C62828"]
                ),
                legend=alt.Legend(title=None),
            ),
        )
        .properties(width=300, height=170)
        .facet(facet=alt.Facet("Модель:N", title=None), columns=3)
    )


def _roc_chart(extra: dict) -> alt.Chart | None:
    rows = [
        {"Модель": short_title(m), "far": p["far"], "tar": p["tar"]}
        for m, curve in (extra.get("roc_curves") or {}).items()
        for p in curve
        if p.get("far") and p.get("tar") is not None
    ]
    if not rows:
        return None
    return (
        alt.Chart(
            pd.DataFrame(rows),
            title="ROC: доля узнанных сотрудников (TAR) при доле принятых «чужих» (FAR)",
        )
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "far:Q",
                title="FAR, логарифмическая шкала",
                scale=alt.Scale(type="log"),
                axis=alt.Axis(format="%"),
            ),
            y=alt.Y("tar:Q", title="TAR", axis=alt.Axis(format="%")),
            color=alt.Color("Модель:N", legend=alt.Legend(title=None)),
        )
        .properties(height=320)
    )


def _history_chart(rows: list[dict]) -> alt.Chart | None:
    ok = [r for r in rows if r.get("status") == "ok" and r.get("tar_far1") is not None]
    if len({r["run_id"] for r in ok}) < 2:
        return None
    d = pd.DataFrame(
        [
            {
                "Модель": short_title(r["method"]),
                "Запуск": _as_dt(r["created_at"]),
                "tar": r["tar_far1"],
            }
            for r in ok
        ]
    )
    return (
        alt.Chart(d, title="TAR при FAR 1 % по запускам")
        .mark_line(point=True)
        .encode(
            x=alt.X("Запуск:T", title=None),
            y=alt.Y("tar:Q", title="TAR при FAR 1 %", axis=alt.Axis(format="%")),
            color=alt.Color("Модель:N", legend=alt.Legend(title=None)),
            tooltip=[
                "Модель",
                alt.Tooltip("Запуск:T", format="%d.%m.%Y %H:%M"),
                alt.Tooltip("tar:Q", format=".1%"),
            ],
        )
        .properties(height=300)
    )


def _as_dt(value) -> datetime | None:
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _render_journal(ctx: AppContext, rows: list[dict], run_id: str) -> None:
    st.markdown("#### Журнал сравнений")
    keys = ["tar_far1", "eer", "d_prime", "rank1", "fnir", "embed_ms"]
    table = [
        [
            local_datetime(r["created_at"]) or "",
            model_title(r["method"]),
            "записи камер" if (r.get("params") or {}).get("source") == "video" else "фотографии",
            *[fmt(k, r.get(k)) for k in keys],
            "выполнено" if r.get("status") == "ok" else "не запускалась",
        ]
        for r in rows
    ]
    with st.expander(f"Все записи журнала ({len(rows)})"):
        info_table(
            [
                "Дата и время",
                "Модель",
                "Данные",
                *[METRIC_BY_KEY[k].title for k in keys],
                "Состояние",
            ],
            table,
            numeric=set(range(3, 3 + len(keys))),
        )
        flat = pd.DataFrame(
            [
                {k: v for k, v in r.items() if k != "params"}
                | {"params": json.dumps(r.get("params") or {}, ensure_ascii=False)}
                for r in rows
            ]
        )
        st.download_button(
            "Скачать журнал (CSV)",
            flat.to_csv(index=False).encode("utf-8-sig"),
            "face_models_journal.csv",
            "text/csv",
            icon=":material/download:",
        )
        st.markdown("**Удалить запуск из журнала** (например, пробный)")
        sure = st.checkbox(
            "Да, удалить выбранный выше запуск — восстановить его будет нельзя",
            key="faces_journal_del_ok",
        )
        if st.button("Удалить запуск", disabled=not sure, icon=":material/delete:"):
            n = delete_run(ctx.db, run_id)
            st.session_state.pop("faces_journal_del_ok", None)
            st.success(f"Удалено записей: {n}")
            st.rerun()


def spec_summary() -> list[list[str]]:
    """Содержимое списка видео для сравнения (для подсказки на странице)."""
    import yaml

    path = PROJECT_ROOT / VIDEOS_SPEC
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [
        [
            Path(v.get("video", "")).name,
            str(v.get("person", "")),
            "сотрудник" if v.get("in_gallery", True) else "посторонний",
        ]
        for v in data.get("videos", [])
    ]
