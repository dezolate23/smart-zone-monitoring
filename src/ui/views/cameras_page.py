"""Справочник камер: номер, название, подразделение и место установки, адрес видеопотока."""

from __future__ import annotations

import re

import streamlit as st

from src.core.services import AppContext
from src.storage.directories import DirectoryError
from src.ui.views import rows, zones_editor
from src.ui.views.common import flash, page_header, page_link, show_flash

MOVING_HELP = (
    "Отметьте для поворотной, переносной камеры или камеры на технике. Система будет "
    "сопоставлять каждый кадр с кадром, на котором нарисована зона, и переносить зону вслед за "
    "изображением. Для неподвижной камеры не отмечайте: обработка немного быстрее."
)

# №, название, подразделение, место, адрес, зон, состояние, движется, примечание, действия
COLUMNS = [0.35, 1.4, 1.4, 1.8, 1.0, 1.0, 1.6, 1.0, 1.3, 0.95]
HEADERS = [
    "№",
    "Название",
    "Подразделение",
    "Место установки",
    "Адрес потока",
    "Зон",
    "Состояние",
    "Движется",
    "Примечание",
    "",
]
NONE = 0  # «не выбрано» в списках подразделений и мест (id в БД начинаются с 1)


def mask_source(source: str | None) -> str:
    """Скрывает пароль камеры при показе адреса потока."""
    if not source:
        return "—"
    return re.sub(r"(://[^:/@]+):[^@/]*@", r"\1:***@", source)


def _place_fields(ctx: AppContext, key: str, location_id: int | None, legacy: str):
    """Подразделение → место установки (из справочника). Возвращает (location_id, текст места).

    Без формы: при смене подразделения список мест обновляется сразу."""
    deps = {d.id: d.name for d in ctx.org.list_departments()}
    locs = ctx.org.list_locations()
    current = ctx.org.get_location(location_id) if location_id else None
    c1, c2 = st.columns(2)
    dep_ids = [NONE, *deps]
    dep_id = c1.selectbox(
        "Подразделение",
        dep_ids,
        index=dep_ids.index(current.department_id) if current else 0,
        format_func=lambda i: "— не выбрано" if i == NONE else deps[i],
        key=f"{key}_dep",
    )
    if dep_id == NONE:
        text = c2.text_input(
            "Место установки (текстом)",
            value=legacy if not current else "",
            placeholder="Цех №3, южная стена",
            help="Чтобы выбирать место из списка, заведите подразделения и места в справочнике "
            "«Подразделения» и выберите подразделение слева.",
            key=f"{key}_text",
        )
        if not deps:
            page_link("departments", "Завести подразделения и места", ":material/apartment:")
        return None, text
    places = {loc.id: loc.name for loc in locs if loc.department_id == dep_id}
    if not places:
        c2.selectbox("Место установки", ["— в подразделении нет мест"], disabled=True)
        page_link("departments", "Добавить место в «Подразделениях»", ":material/apartment:")
        return None, ""
    place_ids = list(places)
    place_id = c2.selectbox(
        "Место установки",
        place_ids,
        index=place_ids.index(current.id) if current and current.id in places else 0,
        format_func=places.get,
        key=f"{key}_place",
    )
    if legacy and not current:
        st.caption(f"Раньше место было указано текстом: «{legacy}» — оно заменится выбранным.")
    return int(place_id), ""


@st.dialog("Добавить камеру", width="large")
def _add_dialog(ctx: AppContext, next_id: int) -> None:
    c1, c2 = st.columns([1, 4])
    new_id = c1.number_input("Номер", min_value=0, step=1, value=next_id)
    name = c2.text_input("Название", placeholder="Вход в ТП-3")
    location_id, location = _place_fields(ctx, "cam_add", None, "")
    source = st.text_input(
        "Адрес видеопотока (необязательно)",
        placeholder="rtsp://camera.example.invalid/stream",
        help="Если камера подключена к сети. Хранится в базе данных системы.",
    )
    note = st.text_input("Примечание")
    moving = st.checkbox("Камера движется", help=MOVING_HELP)
    if st.button("Сохранить", type="primary", icon=":material/save:"):
        try:
            ctx.cameras.save(
                int(new_id),
                name,
                location,
                source,
                True,
                note,
                create=True,
                follow_motion=moving,
                location_id=location_id,
            )
            flash(f"Камера №{int(new_id)} добавлена")
            st.rerun()
        except DirectoryError as exc:
            st.error(str(exc))


@st.dialog("Изменить камеру", width="large")
def _edit_dialog(ctx: AppContext, cid: int) -> None:
    cam = ctx.cameras.get(cid)
    if cam is None:
        st.error(f"Камеры №{cid} уже нет в справочнике.")
        return
    st.markdown(f"**Камера №{cid}** — номер не меняется: к нему привязаны зоны и события.")
    name = st.text_input("Название", value=cam.name, key=f"cam_{cid}_name")
    legacy = "" if cam.location_id else (cam.location or "")
    location_id, location = _place_fields(ctx, f"cam_{cid}", cam.location_id, legacy)
    source = st.text_input(
        "Адрес видеопотока",
        value=cam.source or "",
        placeholder="rtsp://camera.example.invalid/stream",
        help="Например, rtsp://camera.example.invalid/stream Пустое поле — адреса нет.",
        key=f"cam_{cid}_source",
    )
    note = st.text_input("Примечание", value=cam.note, key=f"cam_{cid}_note")
    c3, c4 = st.columns(2)
    active = c3.checkbox(
        "Работает",
        value=bool(cam.active),
        help="Отключённая камера остаётся в справочнике и журнале, но не предлагается для анализа.",
        key=f"cam_{cid}_active",
    )
    moving = c4.checkbox(
        "Камера движется", value=bool(cam.follow_motion), help=MOVING_HELP, key=f"cam_{cid}_moving"
    )
    if st.button("Сохранить", type="primary", icon=":material/save:"):
        try:
            ctx.cameras.save(
                cid,
                name,
                location,
                source,
                active,
                note,
                follow_motion=moving,
                location_id=location_id,
            )
            flash(f"Камера №{cid} сохранена")
            st.rerun()
        except DirectoryError as exc:
            st.error(str(exc))
    st.divider()
    _camera_zones(ctx, cid)


def _go_to_editor(cid: int, zone_id: int | str = "__new__") -> None:
    zones_editor.open_in_editor(cid, zone_id)
    page = st.session_state.get("_szm_pages", {}).get("zones")
    if page is not None:
        st.switch_page(page)


def _camera_zones(ctx: AppContext, cid: int) -> None:
    """Таблица зон камеры внизу окна «Изменить камеру»; ✏️ открывает зону в редакторе."""
    zones = ctx.zones.list_zones(camera_id=cid)
    st.markdown(f"**Зоны камеры** ({len(zones)})")
    can_edit = "zones" in st.session_state.get("_szm_pages", {})
    if zones:
        widths = zones_editor.ZONE_COLUMNS if can_edit else zones_editor.ZONE_COLUMNS[:-1]
        titles = zones_editor.ZONE_HEADERS if can_edit else zones_editor.ZONE_HEADERS[:-1]
        with rows.table(f"camzones_{cid}"):
            rows.header(widths, titles)
            for z in zones:
                r = rows.row(widths)
                for col, text in zip(r, zones_editor.zone_cells(z), strict=False):
                    col.markdown(text)
                if can_edit:
                    edit, _ = rows.actions(
                        r[-1],
                        f"camzone_{z.zone_id}",
                        f"зону #{z.zone_id}",
                        with_delete=False,
                        edit_help=f"Открыть зону #{z.zone_id} в редакторе опасных зон",
                    )
                    if edit:
                        _go_to_editor(cid, z.zone_id)
        st.caption(
            "✏️ — открыть зону в «Редакторе опасных зон» (контур, допуск, поправки по секундам). "
            "Несохранённые изменения камеры в этом окне при переходе пропадут."
        )
    else:
        st.caption("К камере пока не привязано ни одной зоны.")
    if can_edit and st.button("Добавить зону на этой камере", icon=":material/pentagon:"):
        _go_to_editor(cid)


@st.dialog("Удалить камеру")
def _delete_dialog(ctx: AppContext, cid: int) -> None:
    zones = ctx.zones.list_zones()
    used = [z for z in zones if z.camera_id == cid]
    st.markdown(f"**{ctx.cameras.label(cid)}**")
    if used:
        st.warning(
            "Камеру нельзя удалить, пока на ней есть зоны: "
            + ", ".join(f"#{z.zone_id} «{z.name}»" for z in used)
            + ". Удалите зоны в «Редакторе опасных зон» или просто отключите камеру: кнопка "
            "«Изменить» → снять отметку «Работает»."
        )
        return
    st.caption("События журнала с этой камерой сохранятся, но будут показаны по номеру.")
    sure = st.checkbox(f"Подтверждаю удаление камеры №{cid}")
    if st.button("Удалить камеру", type="primary", disabled=not sure, icon=":material/delete:"):
        try:
            ctx.cameras.delete(cid, zones)
            flash(f"Камера №{cid} удалена")
            st.rerun()
        except DirectoryError as exc:
            st.error(str(exc))


def render(ctx: AppContext) -> None:
    page_header(
        "Камеры",
        "Справочник камер: номер, название, подразделение и место установки. По номеру камеры к "
        "ней привязаны опасные зоны и события; в журнале вместо номера показывается название. "
        "Адрес видеопотока позволяет запускать анализ камеры без ввода адреса вручную.",
    )
    show_flash()
    cams = ctx.cameras.list()
    ctx.zones.reload_if_changed()  # зоны могли поменять в редакторе, API или другом процессе
    zones = ctx.zones.list_zones()
    deps = {d.id: d.name for d in ctx.org.list_departments()}
    places = {loc.id: loc for loc in ctx.org.list_locations()}

    if st.button("Добавить камеру", type="primary", icon=":material/add_a_photo:"):
        _add_dialog(ctx, max((c.id for c in cams), default=0) + 1)

    if not cams:
        st.info("Камер пока нет — добавьте первую кнопкой выше.")
        return

    st.caption("Чтобы поправить или удалить камеру, нажмите ✏️ или 🗑 в её строке.")
    with rows.table("cameras"):
        rows.header(COLUMNS, HEADERS)
        for c in cams:
            r = rows.row(COLUMNS)
            place = places.get(c.location_id) if c.location_id else None
            r[0].markdown(f"**{c.id}**")
            r[1].markdown(c.name)
            r[2].markdown(deps.get(place.department_id, "—") if place else "—")
            r[3].markdown(place.name if place else (c.location or "—"))
            r[4].markdown(f"`{mask_source(c.source)}`" if c.source else "—")
            mine = [z for z in zones if z.camera_id == c.id]
            # число зон и их номера — сразу видно, какие зоны посчитаны (отключённые — с пометкой)
            r[5].markdown(
                f"**{len(mine)}**: "
                + ", ".join(f"#{z.zone_id}" + (" (откл.)" if not z.active else "") for z in mine)
                if mine
                else "0"
            )
            r[6].markdown("🟢 работает" if c.active else "⚪ отключена")
            r[7].markdown("🎥 да" if c.follow_motion else "")
            r[8].markdown(c.note or "")
            edit, delete = rows.actions(r[9], f"cam_{c.id}", f"камеру №{c.id}")
            if edit:
                _edit_dialog(ctx, c.id)
            if delete:
                _delete_dialog(ctx, c.id)
