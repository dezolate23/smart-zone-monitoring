"""Карточка события журнала: пойманный кадр и где / когда / кто — по выбранной строке таблицы.

Используется в «Журнале событий» и в крупном виде камеры на «Анализе видео»."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st

from src.core.services import AppContext
from src.storage.event_logger import VIOLATION_STATUSES
from src.storage.models import ProcessingRun
from src.ui.views.common import (
    EVENT_RU,
    event_reason,
    events_to_frame,
    local_datetime,
    status_label,
)

# события, в которых статус допуска относится к человеку в зоне
_ACCESS_EVENTS = {
    "zone_intrusion",
    "zone_enter",
    "zone_dwell_confirmed",
    "access_review_required",
    "access_status_changed",
}

CARD_CSS = """
<style>
.szm-ev-head {border-radius: 8px; padding: .55rem .8rem; font-weight: 700; font-size: 1.15rem;
  margin-bottom: .6rem;}
.szm-ev-bad {background: #d32f2f; color: #fff;}
.szm-ev-ok {background: #E7EEF8; color: #000;}
.szm-ev-table {width: 100%; border-collapse: collapse; color: #000;}
.szm-ev-table td {padding: .35rem .5rem; border-bottom: 1px solid #D3DCE8; vertical-align: top;}
.szm-ev-table td:first-child {font-weight: 700; white-space: nowrap; width: 1%;}
</style>
"""


def is_violation_event(row: dict[str, Any]) -> bool:
    return row.get("event_type") in _ACCESS_EVENTS and row.get("access_status") in (
        VIOLATION_STATUSES
    )


def _video_pos(seconds: Any) -> str:
    s = float(seconds or 0)
    return f"{int(s // 60):02d}:{s % 60:05.2f}"


def _source(ctx: AppContext, run_id: str | None) -> str | None:
    if not run_id:
        return None
    with ctx.db.session() as s:
        run = s.get(ProcessingRun, run_id)
        return run.source if run is not None else None


def _enroll_from_video(ctx: AppContext, row: dict[str, Any], key: str) -> None:
    """«Не узнан / узнан неверно — шаблон лица из этого видео»: лица с исходных кадров события."""
    if row.get("employee_id") is not None:
        st.markdown(
            f"Система узнала здесь сотрудника **«{row.get('employee_name') or row['employee_id']}»**. "
            "Если на видео другой человек, выберите ниже, кто это на самом деле, и постройте его "
            "шаблоны из этого видео: имея шаблоны обоих сотрудников в похожих условиях (каска, "
            "маска, освещение), система будет их различать."
        )
    st.markdown(
        "Система найдёт лицо этого человека на **исходных кадрах видео** (без разметки) в пределах "
        "4 секунд до и после события. Отметьте лица этого человека, выберите сотрудника и "
        "постройте шаблоны — при следующей обработке видео система его узнает."
    )
    store = f"{key}_faces_{row.get('event_id')}"
    if st.button("Найти лица в видео", icon=":material/search:", key=f"{store}_find"):
        with st.spinner("Поиск лиц на кадрах видео…"):
            try:
                st.session_state[store] = ctx.event_face_candidates(row)
            except (ValueError, OSError) as exc:
                st.error(str(exc))
                return
    cands = st.session_state.get(store)
    if cands is None:
        return
    if not cands:
        st.warning(
            "Годных лиц не найдено: человек стоит спиной, лицо закрыто или слишком мелкое. "
            "Загрузите фото лица в «Сотрудниках»."
        )
        return
    st.markdown(f"Найдено лиц: **{len(cands)}**. Снимите отметку с чужих лиц.")
    cols = st.columns(4)
    picked = []
    for i, c in enumerate(cands):
        with cols[i % 4]:
            st.image(c.image, caption=f"{c.t:.1f} с видео · {int(c.size_px)} px", width=150)
            if st.checkbox("Это он", value=True, key=f"{store}_ck{i}"):
                picked.append(c)
    employees = ctx.employees.list()
    by_id = {e.id: e for e in employees}
    emp_id = st.selectbox(
        "Чьё это лицо",
        list(by_id),
        index=None,
        placeholder="Выберите сотрудника",
        format_func=lambda i: (
            f"№{i} · {by_id[i].name}"
            + ("" if by_id[i].consent_reference else " — нет согласия на биометрию")
        ),
        key=f"{store}_emp",
    )
    emp = by_id.get(emp_id)
    if emp is not None and not emp.consent_reference:
        st.warning(
            "У сотрудника нет согласия на обработку биометрии — шаблон построить нельзя. "
            "Внесите реквизиты согласия: «Сотрудники» → ✏️."
        )
    ok = st.checkbox(
        "Подтверждаю наличие согласия"
        + (f": {emp.consent_reference}" if emp is not None and emp.consent_reference else ""),
        key=f"{store}_ok",
    )
    need = [
        text
        for text, done in (
            ("отметьте хотя бы одно лицо", picked),
            ("выберите сотрудника", emp is not None and emp.consent_reference),
            ("отметьте согласие", ok),
        )
        if not done
    ]
    if need:
        st.caption("Чтобы построить шаблоны: " + ", ".join(need) + ".")
    if st.button(
        "Сохранить шаблоны лица",
        type="primary",
        icon=":material/save:",
        disabled=bool(need),
        key=f"{store}_build",
    ):
        try:
            src = _source(ctx, row.get("run_id"))
            n = ctx.enroll_candidates(
                emp.id, picked, source=f"видео {Path(src).name}" if src else None
            )
        except (PermissionError, KeyError, ValueError) as exc:
            st.error(str(exc))
            return
        st.session_state.pop(store, None)
        st.success(
            f"Добавлено шаблонов лица: {n}. Сотрудник «{emp.name}» будет узнаваться при следующей "
            "обработке видео. Чтобы обновить статусы этого видео, запустите его анализ ещё раз."
        )


def _can_enroll(ctx: AppContext, row: dict[str, Any]) -> bool:
    """Предлагать шаблон из видео: событие о допуске с видео обработки, пользователь — админ.

    Блок нужен и неузнанному человеку, и узнанному неверно (принят за другого сотрудника)."""
    user = st.session_state.get("szm_user")
    if user is not None and not user.is_admin:  # справочник сотрудников — дело администратора
        return False
    return row.get("event_type") in _ACCESS_EVENTS and bool(row.get("run_id"))


def enroll_title(row: dict[str, Any]) -> str:
    if row.get("employee_id") is None:
        return "Не узнан? Построить шаблон лица из этого видео"
    return "Узнан неверно? Построить шаблон лица нужного сотрудника из этого видео"


def event_card(
    ctx: AppContext, row: dict[str, Any], title: str | None = None, key: str = "card"
) -> None:
    """Пойманный кадр слева, справа — где и когда это было, кто, статус и причина решения."""
    st.markdown(CARD_CSS, unsafe_allow_html=True)
    bad = is_violation_event(row)
    kind = EVENT_RU.get(row.get("event_type"), row.get("event_type"))
    head = title or (f"⚠ Нарушение: {kind.lower()}" if bad else kind)
    left, right = st.columns([3, 2])
    with left:
        frame = row.get("frame_path")
        if frame and Path(frame).exists():
            st.image(frame, width="stretch", caption="Кадр в момент события (с разметкой зоны)")
        else:
            st.info(
                "Кадр этого события не сохранён (в настройках запуска выключено «кадры событий»)."
            )
    with right:
        cam = ctx.cameras.get(row["camera_id"]) if row.get("camera_id") is not None else None
        zone = ctx.zones.get(row["zone_id"]) if row.get("zone_id") is not None else None
        where = ctx.cameras.label(row.get("camera_id"))
        if cam is not None and getattr(cam, "location", ""):
            where += f" · {cam.location}"
        zone_text = f"#{row.get('zone_id')} «{row.get('zone_name') or (zone.name if zone else '')}»"
        if zone is not None and zone.hazard:
            zone_text += f" — {zone.hazard}"
        when = local_datetime(row.get("timestamp"))
        logged = local_datetime(row.get("created_at"))
        who = row.get("employee_name") or "не распознан"
        conf = row.get("recognition_confidence")
        if conf is not None:
            who += f" (уверенность {float(conf):.2f})"
        source = _source(ctx, row.get("run_id"))
        rows = [
            ("Когда", when or (f"{logged} (время обработки записи)" if logged else None)),
            ("Момент в видео", f"{_video_pos(row.get('video_position_s'))} от начала"),
            ("Где", where),
            ("Зона", zone_text),
            ("Кто", f"{who}, трек {row.get('track_id')}"),
            ("Статус допуска", status_label(row.get("access_status"))),
            ("Причина", event_reason(row) or "—"),
            ("Видео", Path(source).name if source else None),
        ]
        cells = "".join(
            f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>"
            for k, v in rows
            if v
        )
        cls = "szm-ev-bad" if bad else "szm-ev-ok"
        st.markdown(
            f'<div class="szm-ev-head {cls}">{html.escape(head)}</div>'
            f'<table class="szm-ev-table">{cells}</table>',
            unsafe_allow_html=True,
        )
        with st.expander("Как система приняла решение (подробности)"):
            st.json(row.get("details") or {})
    if _can_enroll(ctx, row):
        with st.expander(enroll_title(row), icon=":material/person_search:"):
            _enroll_from_video(ctx, row, key)


def picked_row(selection: Any) -> int | None:
    """Номер выбранной строки: по отметке строки или по выбранной ячейке."""
    if selection is None:
        return None
    rows = list(getattr(selection, "rows", None) or selection.get("rows", []) or [])
    if rows:
        return int(rows[0])
    cells = list(getattr(selection, "cells", None) or selection.get("cells", []) or [])
    if cells:
        cell = cells[0]
        return int(cell[0] if isinstance(cell, list | tuple) else cell["row"])
    return None


@st.dialog("Событие", width="large")
def _event_dialog(ctx: AppContext, row: dict[str, Any], key: str) -> None:
    event_card(ctx, row, key=key)


def events_table_with_card(
    ctx: AppContext,
    rows: list[dict[str, Any]],
    key: str,
    empty: str,
    height: int | None = None,
    default_latest_violation: bool = False,
) -> None:
    """Таблица событий с выбором строки; под ней — карточка выбранного события."""
    df = events_to_frame(rows, ctx.cameras.names())
    if df.empty:
        st.info(empty)
        return
    event = st.dataframe(
        df.drop(columns=["Кадр"], errors="ignore"),
        width="stretch",
        hide_index=True,
        height=height or "auto",
        on_select="rerun",
        # щелчок по любой ячейке строки (или по отметке слева) выбирает событие
        selection_mode=["single-row", "single-cell"],
        key=key,
        column_config={"Уверенность": st.column_config.TextColumn()},
    )
    index = picked_row(getattr(event, "selection", None))
    if index is not None and index < len(rows):
        row = rows[index]
        shown = f"{key}__shown"
        ident = str(row.get("event_id") or index)
        if st.session_state.get(shown) != ident:  # новый выбор — сразу окно с кадром
            st.session_state[shown] = ident
            _event_dialog(ctx, row, f"{key}_dlg")
        st.markdown("#### Выбранное событие")
        event_card(ctx, row, key=f"{key}_card")
        return
    st.session_state.pop(f"{key}__shown", None)
    if default_latest_violation:
        latest = next((r for r in rows if is_violation_event(r) and r.get("frame_path")), None)
        if latest is not None:
            st.markdown("#### Последнее нарушение")
            st.caption("Нажмите на строку таблицы выше — сразу откроется кадр этого события.")
            event_card(ctx, latest, key=f"{key}_last")
            return
    st.caption("Нажмите на строку таблицы — сразу откроется кадр, где и когда это было.")
