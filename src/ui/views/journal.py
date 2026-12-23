from __future__ import annotations

import json

import streamlit as st

from src.core.services import AppContext
from src.storage.event_logger import query_events, summarize_entries
from src.ui.views.common import (
    EVENT_RU,
    STATUS_RU,
    camera_label,
    events_to_frame,
    page_header,
    status_label,
)
from src.ui.views.event_card import events_table_with_card
from src.ui.views.event_filters import event_filters

JOURNAL_LIMIT = 20000  # записей за выбранный период, читаемых из журнала


def render(ctx: AppContext) -> None:
    page_header(
        "Журнал событий",
        "Все входы и выходы из опасных зон. Отфильтруйте события по дате, сотруднику, "
        "подразделению, камере и зоне, откройте кадр и проверьте решение системы. События со "
        "статусом, отличным от «Допущен», проверяет оператор.",
    )
    with st.container(border=True):
        flt = event_filters(ctx, key="journal_flt")
    everything = query_events(ctx.db, limit=JOURNAL_LIMIT, **flt.query())
    rows = flt.people(everything)
    if not rows:
        if flt.start is None and not flt.by_people:
            st.info("Журнал пуст. События появятся после обработки видео в разделе «Анализ видео».")
        else:
            st.info(f"Нет событий под выбранные условия ({flt.label}).")
        return

    violations = summarize_entries(everything)["violation_rows"]
    shown = {id(r) for r in rows}
    violations = [r for r in violations if id(r) in shown]
    review = sum(1 for r in rows if r["event_type"] == "access_review_required")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Всего событий", len(rows))
    s2.metric("На проверку", review, help="События, которые должен проверить оператор")
    for col, status in ((s3, "denied"), (s4, "unknown"), (s5, "uncertain")):
        col.metric(status_label(status), sum(1 for r in violations if r["access_status"] == status))
    st.caption(
        "Цветные карточки — нарушения: входы в опасные зоны без подтверждённого допуска, по статусу. "
        f"Период: {flt.label}."
    )

    with st.container(border=True):
        only_review = st.toggle("Показать только события, требующие проверки оператором")
        c1, c2, c3, c4, c5 = st.columns(5)
        cams = sorted({r["camera_id"] for r in rows})
        zones = sorted({r["zone_id"] for r in rows})
        runs = sorted({r["run_id"] for r in rows})
        cam_names = ctx.cameras.names()
        f_cam = c1.multiselect(
            "Камера", cams, format_func=lambda c: camera_label(cam_names, c), placeholder="все"
        )
        f_zone = c2.multiselect("Зона", zones, placeholder="все")
        f_type = c3.multiselect(
            "Тип события", list(EVENT_RU), format_func=EVENT_RU.get, placeholder="все"
        )
        f_status = c4.multiselect(
            "Статус доступа",
            [k for k in STATUS_RU if k],
            format_func=status_label,
            placeholder="все",
        )
        f_run = c5.multiselect("Запуск", runs, format_func=lambda r: r[:8], placeholder="все")

    def keep(r):
        return (
            (not f_cam or r["camera_id"] in f_cam)
            and (not f_zone or r["zone_id"] in f_zone)
            and (not f_type or r["event_type"] in f_type)
            and (not f_status or r["access_status"] in f_status)
            and (not f_run or r["run_id"] in f_run)
            and (not only_review or r["event_type"] == "access_review_required")
        )

    filtered = [r for r in rows if keep(r)]
    st.caption(f"Показано {len(filtered)} из {len(rows)}")
    df = events_to_frame(filtered, cam_names)
    if df.empty:
        st.info("Нет событий под выбранные условия.")
        return
    events_table_with_card(
        ctx,
        filtered,
        key="journal_table",
        empty="Нет событий под выбранные условия.",
        height=min(560, 40 + 35 * len(df)),
    )

    export = [{**r, "created_at": str(r["created_at"])} for r in filtered]
    e1, e2, _ = st.columns([1, 1, 3])
    e1.download_button(
        "Экспорт CSV",
        df.to_csv(index=False).encode("utf-8-sig"),
        "events.csv",
        "text/csv",
        icon=":material/download:",
    )
    e2.download_button(
        "Экспорт JSON",
        json.dumps(export, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
        "events.json",
        "application/json",
        icon=":material/download:",
    )
