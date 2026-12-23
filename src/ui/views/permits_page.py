"""Справочник видов допусков и реестр допусков сотрудников со сроками действия."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta

import streamlit as st

from src.access.permits import EXPIRING_DAYS, PERMIT_STATUS_RU, permit_status
from src.core.services import AppContext
from src.storage.directories import DirectoryError
from src.ui.views import rows as rows_ui
from src.ui.views.common import flash, page_header, show_flash


def ru_date(iso: str | None, empty: str = "—") -> str:
    return date.fromisoformat(iso).strftime("%d.%m.%Y") if iso else empty


def permit_form(
    ctx: AppContext,
    key: str,
    employee_id: int | None = None,
    permit: dict | None = None,
    on_saved: Callable[[str], None] | None = None,
):
    """Форма выдачи (permit=None) или изменения допуска. employee_id — зафиксировать сотрудника.

    on_saved(сообщение) — что сделать после сохранения (в окне сотрудника — перерисовать только
    окно); по умолчанию — сообщение и перезапуск страницы."""
    types = ctx.permits.list_types()
    if not types:
        st.info(
            "Сначала заполните справочник видов допусков (вкладка «Виды допусков» раздела «Допуски»)."
        )
        return
    employees = ctx.employees.list()
    emp_names = {e.id: f"#{e.id} · {e.name}" for e in employees}
    type_names = {t.id: t.name for t in types}
    with st.form(key, clear_on_submit=permit is None):
        c1, c2 = st.columns(2)
        if employee_id is None and permit is None:
            emp = c1.selectbox("Сотрудник", list(emp_names), format_func=emp_names.get)
        else:
            emp = permit["employee_id"] if permit else employee_id
            c1.text_input("Сотрудник", value=emp_names.get(emp, f"#{emp}"), disabled=True)
        type_ids = list(type_names)
        tid = c2.selectbox(
            "Вид допуска",
            type_ids,
            format_func=type_names.get,
            index=type_ids.index(permit["permit_type_id"]) if permit else 0,
        )
        c3, c4, c5, c6 = st.columns([2, 1.3, 1.3, 1])
        number = c3.text_input("№ удостоверения / наряда", value=permit["number"] if permit else "")
        vf = c4.date_input(
            "Действует с",
            value=(
                date.fromisoformat(permit["valid_from"])
                if permit and permit["valid_from"]
                else date.today()
            ),
            format="DD.MM.YYYY",
        )
        vt = c5.date_input(
            "по",
            value=(
                date.fromisoformat(permit["valid_to"])
                if permit and permit["valid_to"]
                else date.today() + timedelta(days=365)
            ),
            format="DD.MM.YYYY",
        )
        unlimited = c6.checkbox(
            "Бессрочно",
            value=bool(permit) and not permit["valid_to"],
            help="Дата «по» не учитывается",
        )
        note = st.text_input("Примечание", value=permit["note"] if permit else "")
        label = "Сохранить изменения" if permit else "Сохранить допуск"
        if st.form_submit_button(label, type="primary", icon=":material/save:"):
            if emp is None:
                st.error("Выберите сотрудника")
                return
            try:
                ctx.permits.save_permit(
                    emp,
                    tid,
                    number,
                    vf,
                    None if unlimited else vt,
                    note,
                    permit_id=permit["id"] if permit else None,
                )
                msg = "Допуск сохранён" if permit else f"Допуск «{type_names[tid]}» выдан"
                if on_saved is not None:
                    on_saved(msg)
                flash(msg)
                st.rerun()
            except DirectoryError as exc:
                st.error(str(exc))


@st.dialog("Изменить или продлить допуск", width="large")
def _permit_edit_dialog(ctx: AppContext, permit: dict) -> None:
    permit_form(ctx, f"permit_edit_{permit['id']}", permit=permit)


@st.dialog("Удалить допуск")
def _permit_delete_dialog(ctx: AppContext, permit: dict) -> None:
    st.markdown(
        f"**{permit['employee_name']}** · {permit['permit_type']} · "
        f"№ {permit['number'] or '—'} · по {ru_date(permit['valid_to'], 'бессрочно')}"
    )
    sure = st.checkbox("Подтверждаю удаление этого допуска")
    if st.button("Удалить допуск", type="primary", disabled=not sure, icon=":material/delete:"):
        ctx.permits.delete_permit(permit["id"])
        flash("Допуск удалён")
        st.rerun()


PERMIT_HEADERS = ["Вид допуска", "№ удостоверения", "Действует с", "по", "Состояние", ""]
PERMIT_COLUMNS = [2.0, 1.4, 1.0, 1.0, 1.4, 0.95]


def permit_rows(ctx: AppContext, permits: list[dict], name: str, with_employee: bool = True):
    """Таблица допусков с пиктограммами ✏️ (изменить, продлить) и 🗑 (удалить) в строке."""
    widths = ([1.8] if with_employee else []) + PERMIT_COLUMNS
    titles = (["Сотрудник"] if with_employee else []) + PERMIT_HEADERS
    today = date.today()
    with rows_ui.table(name):
        rows_ui.header(widths, titles)
        for p in permits:
            r = rows_ui.row(widths)
            cells = [p["employee_name"]] if with_employee else []
            cells += [
                f"**{p['permit_type']}**",
                p["number"] or "—",
                ru_date(p["valid_from"]),
                ru_date(p["valid_to"], "бессрочно"),
                PERMIT_STATUS_RU[permit_status(p["valid_from"], p["valid_to"], today)],
            ]
            for col, text in zip(r, cells, strict=False):
                col.markdown(text)
            edit, delete = rows_ui.actions(r[-1], f"{name}_{p['id']}", "допуск")
            if edit:
                _permit_edit_dialog(ctx, p)
            if delete:
                _permit_delete_dialog(ctx, p)


def render(ctx: AppContext) -> None:
    page_header(
        "Допуски",
        "Какие допуски есть у сотрудников и до какого числа они действуют. В редакторе зон для "
        "зоны указываются нужные виды допусков — система сама пускает сотрудников с действующим "
        "допуском, а с истёкшим отмечает «Нет допуска».",
    )
    show_flash()
    tab_reg, tab_types = st.tabs(
        [":material/assignment_ind: Допуски сотрудников", ":material/category: Виды допусков"]
    )
    with tab_reg:
        _registry(ctx)
    with tab_types:
        _types(ctx)


def _registry(ctx: AppContext) -> None:
    rows = ctx.permits.list_permits()
    today = date.today()
    statuses = [permit_status(p["valid_from"], p["valid_to"], today) for p in rows]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Всего допусков", len(rows))
    m2.metric("Действуют", statuses.count("valid") + statuses.count("expiring"))
    m3.metric(
        "Скоро истекают",
        statuses.count("expiring"),
        help=f"Срок заканчивается в ближайшие {EXPIRING_DAYS} дней",
    )
    m4.metric("Истекли", statuses.count("expired"))

    with st.expander("Выдать допуск", icon=":material/add:", expanded=not rows):
        if not ctx.employees.list():
            st.info("Сначала добавьте сотрудников.")
        else:
            permit_form(ctx, "permit_add")

    if not rows:
        st.info("Допусков пока нет.")
        return
    c1, c2 = st.columns(2)
    f_status = c1.multiselect(
        "Состояние", list(PERMIT_STATUS_RU), format_func=PERMIT_STATUS_RU.get, placeholder="все"
    )
    f_emp = c2.multiselect(
        "Сотрудник", sorted({p["employee_name"] for p in rows}), placeholder="все"
    )
    shown = [
        p
        for p, s in zip(rows, statuses, strict=True)
        if (not f_status or s in f_status) and (not f_emp or p["employee_name"] in f_emp)
    ]
    if not shown:
        st.info("Под выбранные условия допусков нет.")
        return
    st.caption("✏️ — изменить или продлить допуск, 🗑 — удалить.")
    permit_rows(ctx, shown, "permits")


def _types(ctx: AppContext) -> None:
    types = ctx.permits.list_types()
    zones = ctx.zones.list_zones()
    issued: dict[int, int] = {}
    for p in ctx.permits.list_permits():
        issued[p["permit_type_id"]] = issued.get(p["permit_type_id"], 0) + 1
    if types:
        with rows_ui.table("permit_types"):
            rows_ui.header(TYPE_COLUMNS, TYPE_HEADERS)
            for t in types:
                r = rows_ui.row(TYPE_COLUMNS)
                r[0].markdown(f"**{t.name}**")
                r[1].markdown(t.description or "")
                r[2].markdown(str(issued.get(t.id, 0)))
                r[3].markdown(
                    ", ".join(
                        f"#{z.zone_id} {z.name}" for z in zones if t.id in z.required_permit_ids
                    )
                    or "—"
                )
                edit, delete = rows_ui.actions(r[4], f"ptype_{t.id}", f"вид «{t.name}»")
                if edit:
                    _type_dialog(ctx, t.id)
                if delete:
                    _type_delete_dialog(ctx, t.id, issued.get(t.id, 0))
    else:
        st.info(
            "Справочник пуст. Добавьте свои виды допусков или типовые: электробезопасность "
            "(группы III–V), работы на высоте, наряд-допуск, газоопасные работы, грузоподъёмные механизмы."
        )
    if st.button("Добавить типовые виды допусков", icon=":material/playlist_add:"):
        n = ctx.permits.add_typical_types()
        flash(f"Добавлено видов допусков: {n}" if n else "Все типовые виды уже есть")
        st.rerun()

    with st.form("permit_type_add", clear_on_submit=True):
        st.markdown("**Новый вид допуска**")
        c1, c2 = st.columns([1, 2])
        name = c1.text_input("Название", placeholder="Работы на высоте")
        descr = c2.text_input("Описание", placeholder="Удостоверение о допуске к работам на высоте")
        if st.form_submit_button("Сохранить", type="primary", icon=":material/save:"):
            try:
                ctx.permits.save_type(name, descr)
                flash(f"Вид допуска «{name.strip()}» добавлен")
                st.rerun()
            except DirectoryError as exc:
                st.error(str(exc))


TYPE_HEADERS = ["Вид допуска", "Описание", "Выдано", "Требуется в зонах", ""]
TYPE_COLUMNS = [1.8, 2.6, 0.7, 2.0, 0.95]


def _get_type(ctx: AppContext, type_id: int):
    return next((t for t in ctx.permits.list_types() if t.id == type_id), None)


@st.dialog("Изменить вид допуска", width="large")
def _type_dialog(ctx: AppContext, type_id: int) -> None:
    t = _get_type(ctx, type_id)
    if t is None:
        st.error("Такого вида допуска уже нет.")
        return
    c1, c2 = st.columns([1, 2])
    name = c1.text_input("Название", value=t.name)
    descr = c2.text_input("Описание", value=t.description)
    if st.button("Сохранить", type="primary", icon=":material/save:"):
        try:
            ctx.permits.save_type(name, descr, type_id=type_id)
            flash(f"Вид допуска «{name.strip()}» сохранён")
            st.rerun()
        except DirectoryError as exc:
            st.error(str(exc))


@st.dialog("Удалить вид допуска")
def _type_delete_dialog(ctx: AppContext, type_id: int, issued: int) -> None:
    t = _get_type(ctx, type_id)
    if t is None:
        st.error("Такого вида допуска уже нет.")
        return
    st.markdown(f"**{t.name}**")
    used = [z for z in ctx.zones.list_zones() if type_id in z.required_permit_ids]
    st.warning(
        f"Будут удалены и выданные допуски этого вида ({issued})"
        + (
            ", а из требований зон "
            + ", ".join(f"#{z.zone_id} «{z.name}»" for z in used)
            + " он будет убран"
            if used
            else ""
        )
        + "."
    )
    sure = st.checkbox(f"Подтверждаю удаление вида «{t.name}»")
    if st.button(
        "Удалить вид допуска", type="primary", disabled=not sure, icon=":material/delete:"
    ):
        n = ctx.delete_permit_type(type_id)
        flash(f"Вид допуска удалён, вместе с ним — выданных допусков: {n}")
        st.rerun()
