"""Справочник «Подразделения» и подчинённый ему справочник «Места установки»."""

from __future__ import annotations

import streamlit as st

from src.core.services import AppContext
from src.storage.directories import DirectoryError
from src.ui.views import rows
from src.ui.views.common import flash, page_header, page_link, show_flash

DEP_COLUMNS = [2.2, 1.8, 0.6, 0.6, 2.0, 0.9]
DEP_HEADERS = ["Подразделение", "Руководитель", "Мест", "Камер", "Примечание", ""]
LOC_COLUMNS = [1.8, 2.0, 1.6, 2.0, 0.9]
LOC_HEADERS = ["Подразделение", "Место установки", "Камеры", "Примечание", ""]
ALL = -1  # «все подразделения» в фильтре мест


# ---------------------------------------------------------------- подразделения
@st.dialog("Подразделение", width="large")
def _department_dialog(ctx: AppContext, dep_id: int | None) -> None:
    dep = ctx.org.get_department(dep_id) if dep_id else None
    name = st.text_input("Название", value=dep.name if dep else "", placeholder="Цех №2")
    head = st.text_input(
        "Руководитель", value=dep.head if dep else "", placeholder="Начальник цеха Петров П. П."
    )
    note = st.text_input("Примечание", value=dep.note if dep else "")
    if st.button("Сохранить", type="primary", icon=":material/save:"):
        try:
            d = ctx.org.save_department(name, head, note, dep_id)
            flash(f"Подразделение «{d.name}» сохранено")
            st.rerun()
        except DirectoryError as exc:
            st.error(str(exc))


@st.dialog("Удалить подразделение")
def _department_delete_dialog(ctx: AppContext, dep_id: int) -> None:
    dep = ctx.org.get_department(dep_id)
    if dep is None:
        st.error("Подразделения уже нет.")
        return
    st.markdown(f"**{dep.name}**")
    places = ctx.org.list_locations(dep_id)
    if places:
        st.warning(
            "Подразделение нельзя удалить, пока в нём есть места установки: "
            + ", ".join(f"«{p.name}»" for p in places)
            + ". Сначала удалите их в списке мест ниже."
        )
        return
    sure = st.checkbox(f"Подтверждаю удаление подразделения «{dep.name}»")
    if st.button("Удалить", type="primary", disabled=not sure, icon=":material/delete:"):
        try:
            ctx.org.delete_department(dep_id)
            flash(f"Подразделение «{dep.name}» удалено")
            st.rerun()
        except DirectoryError as exc:
            st.error(str(exc))


# ---------------------------------------------------------------- места установки
@st.dialog("Место установки", width="large")
def _location_dialog(ctx: AppContext, loc_id: int | None, dep_default: int | None) -> None:
    deps = {d.id: d.name for d in ctx.org.list_departments()}
    loc = ctx.org.get_location(loc_id) if loc_id else None
    current = loc.department_id if loc else dep_default
    ids = list(deps)
    dep_id = st.selectbox(
        "Подразделение",
        ids,
        index=ids.index(current) if current in ids else 0,
        format_func=deps.get,
    )
    name = st.text_input(
        "Место установки", value=loc.name if loc else "", placeholder="Демо-площадка А"
    )
    note = st.text_input("Примечание", value=loc.note if loc else "")
    if st.button("Сохранить", type="primary", icon=":material/save:"):
        try:
            saved = ctx.org.save_location(int(dep_id), name, note, loc_id)
            flash(f"Место «{saved.name}» сохранено")
            st.rerun()
        except DirectoryError as exc:
            st.error(str(exc))


@st.dialog("Удалить место установки")
def _location_delete_dialog(ctx: AppContext, loc_id: int) -> None:
    loc = ctx.org.get_location(loc_id)
    if loc is None:
        st.error("Места уже нет.")
        return
    st.markdown(f"**{ctx.org.location_labels().get(loc_id, loc.name)}**")
    cams = ctx.org.cameras_at().get(loc_id, [])
    if cams:
        st.warning(
            "Место нельзя удалить, пока здесь установлены камеры: "
            + ", ".join(ctx.cameras.label(c) for c in cams)
            + ". Выберите для них другое место в справочнике «Камеры»."
        )
        return
    sure = st.checkbox(f"Подтверждаю удаление места «{loc.name}»")
    if st.button("Удалить", type="primary", disabled=not sure, icon=":material/delete:"):
        try:
            ctx.org.delete_location(loc_id)
            flash(f"Место «{loc.name}» удалено")
            st.rerun()
        except DirectoryError as exc:
            st.error(str(exc))


# ---------------------------------------------------------------- страница
def render(ctx: AppContext) -> None:
    page_header(
        "Подразделения",
        "Подразделения предприятия и подчинённый им справочник мест установки камер. Место "
        "установки выбирается у камеры в справочнике «Камеры»: сначала подразделение, затем место.",
    )
    show_flash()
    deps = ctx.org.list_departments()
    locs = ctx.org.list_locations()
    cams_at = ctx.org.cameras_at()

    st.subheader("Подразделения")
    if st.button("Добавить подразделение", type="primary", icon=":material/domain_add:"):
        _department_dialog(ctx, None)
    if not deps:
        st.info("Подразделений пока нет — добавьте первое кнопкой выше.")
        return
    with rows.table("departments"):
        rows.header(DEP_COLUMNS, DEP_HEADERS)
        for d in deps:
            mine = [loc for loc in locs if loc.department_id == d.id]
            r = rows.row(DEP_COLUMNS)
            r[0].markdown(f"**{d.name}**")
            r[1].markdown(d.head or "—")
            r[2].markdown(str(len(mine)))
            r[3].markdown(str(sum(len(cams_at.get(loc.id, [])) for loc in mine)))
            r[4].markdown(d.note or "")
            edit, delete = rows.actions(r[5], f"dep_{d.id}", f"подразделение «{d.name}»")
            if edit:
                _department_dialog(ctx, d.id)
            if delete:
                _department_delete_dialog(ctx, d.id)

    st.subheader("Места установки")
    dep_names = {d.id: d.name for d in deps}
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    shown = c1.selectbox(
        "Подразделение",
        [ALL, *dep_names],
        format_func=lambda i: "Все подразделения" if i == ALL else dep_names[i],
        key="org_dep_filter",
    )
    if c2.button("Добавить место", type="primary", icon=":material/add_location_alt:"):
        _location_dialog(ctx, None, None if shown == ALL else shown)
    view = [loc for loc in locs if shown in (ALL, loc.department_id)]
    view.sort(key=lambda x: (dep_names.get(x.department_id, ""), x.name))
    if not view:
        st.info("Мест установки пока нет — добавьте кнопкой «Добавить место».")
    else:
        with rows.table("locations"):
            rows.header(LOC_COLUMNS, LOC_HEADERS)
            for loc in view:
                r = rows.row(LOC_COLUMNS)
                r[0].markdown(dep_names.get(loc.department_id, "—"))
                r[1].markdown(f"**{loc.name}**")
                cams = cams_at.get(loc.id, [])
                r[2].markdown(", ".join(ctx.cameras.label(c) for c in cams) or "—")
                r[3].markdown(loc.note or "")
                edit, delete = rows.actions(r[4], f"loc_{loc.id}", f"место «{loc.name}»")
                if edit:
                    _location_dialog(ctx, loc.id, loc.department_id)
                if delete:
                    _location_delete_dialog(ctx, loc.id)
    page_link(
        "cameras", "Выбрать место у камеры — в справочнике «Камеры»", ":material/linked_camera:"
    )
