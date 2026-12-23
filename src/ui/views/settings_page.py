"""Настройки системы: распознавание лица сотрудника (модель и момент распознавания)."""

from __future__ import annotations

import streamlit as st

from src.core.services import AppContext
from src.core.settings import save_user_settings, user_settings_path
from src.ui.views.common import MODELS_RU, STRATEGIES_RU, page_header, page_link, step


def _readiness(ctx: AppContext) -> None:
    employees = ctx.employees.list()
    counts = ctx.employees.template_counts()
    with_faces = sum(1 for e in employees if counts.get(e.id))
    if with_faces:
        st.success(f"Шаблоны лица есть у {with_faces} из {len(employees)} сотрудников.")
        return
    st.warning("Ни у одного сотрудника нет шаблона лица — по лицу никто не будет узнан.")
    page_link("employees", "Открыть «Сотрудники»", ":material/badge:")


def render(ctx: AppContext) -> None:
    page_header(
        "Настройки",
        "Сотрудник узнаётся по лицу. Здесь выбираются модель распознавания и момент, когда "
        "распознаётся лицо. Изменения действуют со следующей обработки видео, перезапуск не нужен.",
    )
    rec = ctx.settings.recognition
    _readiness(ctx)

    with st.form("settings_form"):
        step(1, "Распознавание лица")
        d1, d2 = st.columns(2)
        face_model = d1.selectbox(
            "Модель по умолчанию",
            list(MODELS_RU),
            index=list(MODELS_RU).index(rec.model),
            format_func=MODELS_RU.get,
        )
        strategy = d2.selectbox(
            "Когда распознавать лицо",
            list(STRATEGIES_RU),
            index=list(STRATEGIES_RU).index(rec.strategy),
            format_func=STRATEGIES_RU.get,
        )
        saved = st.form_submit_button("Сохранить настройки", type="primary", icon=":material/save:")

    if saved:
        try:
            new = save_user_settings({"recognition": {"model": face_model, "strategy": strategy}})
            ctx.apply_settings(new)
            st.session_state.pop("last_result", None)
            st.success("Настройки сохранены. Действуют со следующей обработки.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Настройки не сохранены: {exc}")

    st.divider()
    user = user_settings_path()
    st.caption(
        f"Настройки из этой страницы хранятся в `{user.relative_to(user.parents[1]).as_posix()}` и "
        "имеют приоритет над `config/config.yaml`."
    )
    if user.is_file() and st.button(
        "Вернуть значения из config.yaml", icon=":material/restart_alt:"
    ):
        # только раздел распознавания: параметры входа в зону сбрасываются в «Экспериментах»
        from src.core.settings import reset_user_section

        ctx.apply_settings(reset_user_section("recognition"))
        st.rerun()
