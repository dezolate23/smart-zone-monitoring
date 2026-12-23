from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from src.access.permits import permit_status
from src.core.services import AppContext
from src.storage.event_logger import query_events
from src.ui.views.common import (
    camera_label,
    event_counts,
    events_to_frame,
    page_header,
    page_link,
    runs_frame,
)


def _setup_card(col, done: bool, title: str, detail: str, link_key: str, link_label: str) -> None:
    with col.container(border=True):
        mark = ":green[:material/check_circle:]" if done else ":material/radio_button_unchecked:"
        st.markdown(f"{mark} **{title}**")
        st.caption(detail)
        page_link(link_key, link_label, ":material/arrow_forward:")


def render(ctx: AppContext) -> None:
    page_header(
        "Главная панель",
        "Сводка по системе: что настроено, что обнаружено и что требует внимания оператора.",
    )
    runs = runs_frame(ctx)
    counts = event_counts(ctx)
    zones = ctx.zones.list_zones()
    employees = ctx.employees.list()
    templates = ctx.employees.template_counts()
    zone_cams = {z.camera_id for z in zones}
    run_cams = set(runs["Камера"].dropna().astype(int)) if not runs.empty else set()
    finished = runs.dropna(subset=["FPS"]) if not runs.empty else runs

    # ---- подготовка к работе
    with_faces = sum(1 for e in employees if templates.get(e.id))
    steps_done = [bool(employees), bool(zones), not runs.empty]
    user = st.session_state.get("szm_user")
    if not all(steps_done) and (user is None or user.is_admin):  # настройка — дело администратора
        st.subheader("Подготовка к работе")
        st.caption("Выполните шаги по порядку — после этого система готова к анализу записей.")
    else:
        st.subheader("Состояние системы")
    c1, c2, c3 = st.columns(3)
    _setup_card(
        c1,
        steps_done[0],
        "1. Сотрудники",
        f"Добавлено: {len(employees)}, с шаблонами лица: {with_faces}",
        "employees",
        "Открыть «Сотрудники»",
    )
    _setup_card(
        c2,
        steps_done[1],
        "2. Опасные зоны",
        f"Зон: {len(zones)}, активных: {sum(z.active for z in zones)}",
        "zones",
        "Открыть редактор зон",
    )
    _setup_card(
        c3,
        steps_done[2],
        "3. Анализ видео",
        f"Запусков обработки: {len(runs)}",
        "analysis",
        "Обработать видео",
    )

    # ---- показатели
    st.subheader("Показатели")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Камер", len(zone_cams | run_cams | {c.id for c in ctx.cameras.list()}))
    m2.metric(
        "Людей",
        int(finished["Треков"].sum()) if not finished.empty else 0,
        help="Сколько людей (треков) обнаружено во всех обработанных записях",
    )
    m3.metric("Входов в зоны", counts["enters"])
    m4.metric(
        "Нарушений",
        counts["violations"],
        help="Входы в опасные зоны без подтверждённого допуска: «Нет допуска», «Неизвестный» "
        "или «Неопределённо»",
    )
    m5.metric("На проверку", counts["review"], help="События, которые должен проверить оператор")
    if counts["review"]:
        with st.container(border=True):
            st.markdown(
                f"🔔 **{counts['review']} событий ждут проверки оператором.** "
                "Решение системы — подсказка, а не основание для санкций."
            )
            page_link("journal", "Перейти в журнал событий", ":material/fact_check:")
    if user is None or user.is_admin:
        today = date.today()
        sts = [
            permit_status(p["valid_from"], p["valid_to"], today) for p in ctx.permits.list_permits()
        ]
        if sts.count("expiring") or sts.count("expired"):
            with st.container(border=True):
                st.markdown(
                    f"📋 **Допуски сотрудников:** скоро истекают — {sts.count('expiring')}, "
                    f"истекли — {sts.count('expired')}. С истёкшим допуском сотрудник получает "
                    "«Нет допуска» в зонах, где этот допуск нужен."
                )
                page_link("permits", "Открыть «Допуски»", ":material/verified:")

    # ---- последние события и зоны
    st.subheader("Последние события")
    recent = events_to_frame(query_events(ctx.db, limit=8), ctx.cameras.names())
    if recent.empty:
        st.info("Событий пока нет. Они появятся после обработки видео.")
    else:
        st.dataframe(
            recent[["Дата и время", "Зона", "Тип события", "Статус доступа", "Сотрудник"]],
            width="stretch",
            hide_index=True,
        )

    st.subheader("Опасные зоны")
    if not zones:
        st.info("Зоны не заданы.")
        page_link("zones", "Нарисовать зону", ":material/pentagon:")
    else:
        names = {e.id: e.name for e in employees}
        cam_names = ctx.cameras.names()
        ptypes = ctx.permits.type_names()
        st.dataframe(
            [
                {
                    "Зона": f"#{z.zone_id} · {z.name}",
                    "Камера": camera_label(cam_names, z.camera_id),
                    "Опасность": z.hazard or "—",
                    "Вход засчитывается через, с": z.dwell_threshold_seconds,
                    "Нужные допуски": ", ".join(
                        ptypes.get(i, f"#{i}") for i in z.required_permit_ids
                    )
                    or "—",
                    "Список допуска": ", ".join(
                        names.get(i, f"#{i}") for i in z.allowed_employee_ids
                    )
                    or ("—" if z.required_permit_ids else "никто"),
                    "Состояние": "🟢 активна" if z.active else "⚪ выключена",
                }
                for z in zones
            ],
            width="stretch",
            hide_index=True,
        )

    # ---- запуски
    st.subheader("Последние запуски обработки")
    if runs.empty:
        st.info("Запусков ещё не было.")
        return
    view = pd.DataFrame(
        {
            "Начало": pd.to_datetime(runs["Начало"]).dt.strftime("%d.%m.%Y %H:%M"),
            "Видео": runs["Источник"].map(lambda s: Path(str(s)).name if s else "—"),
            "Камера": runs["Камера"],
            "Кадров": runs["Кадров"],
            "Людей": runs["Треков"],
            "Событий": runs["Событий"],
            "Скорость, кадр/с": runs["FPS"],
        }
    ).head(10)
    st.dataframe(
        view,
        width="stretch",
        hide_index=True,
        column_config={"Скорость, кадр/с": st.column_config.NumberColumn(format="%.1f")},
    )
