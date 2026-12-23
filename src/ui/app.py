"""Streamlit-интерфейс прототипа (русский язык).

Запуск: python -m src.main ui   (или streamlit run src/ui/app.py)
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(
    page_title="Контроль опасных зон",
    page_icon=str(ROOT / "src" / "ui" / "assets" / "icon.svg"),
    layout="wide",
)

from src.admin.users import can_open
from src.core.services import AppContext
from src.ui.auth_ui import current_user, forced_change_screen, login_screen, sidebar_user_block
from src.ui.views import (
    admin,
    analysis,
    cameras_page,
    dashboard,
    departments_page,
    employees,
    experiments,
    journal,
    permits_page,
    settings_page,
    users_page,
    zones_editor,
)
from src.ui.views.common import ASSETS, inject_css, register_pages
from src.version import __version__

# раздел меню → (ключ страницы, функция, название, иконка); доступ по ролям — src/admin/users.py
MENU: dict[str, list[tuple[str, Callable[[AppContext], None], str, str]]] = {
    "Работа": [
        ("dashboard", dashboard.render, "Главная панель", ":material/space_dashboard:"),
        ("analysis", analysis.render, "Анализ видео", ":material/videocam:"),
        ("journal", journal.render, "Журнал событий", ":material/fact_check:"),
    ],
    "Справочники": [
        ("departments", departments_page.render, "Подразделения", ":material/apartment:"),
        ("cameras", cameras_page.render, "Камеры", ":material/linked_camera:"),
        ("zones", zones_editor.render, "Редактор опасных зон", ":material/pentagon:"),
        ("employees", employees.render, "Сотрудники", ":material/badge:"),
        ("permits", permits_page.render, "Допуски", ":material/verified:"),
    ],
    "Сервис": [
        ("settings", settings_page.render, "Настройки", ":material/tune:"),
        ("users", users_page.render, "Пользователи", ":material/manage_accounts:"),
        ("experiments", experiments.render, "Эксперименты", ":material/science:"),
        ("admin", admin.render, "Администрирование", ":material/admin_panel_settings:"),
    ],
}


@st.cache_resource(show_spinner="Запуск системы…")
def _context() -> AppContext:
    return AppContext()


def _page(ctx: AppContext, key: str, render, title: str, icon: str, default: bool):
    def run() -> None:
        render(ctx)

    run.__name__ = key  # Streamlit строит адрес страницы по имени функции
    return st.Page(run, title=title, icon=icon, url_path=key, default=default)


def main() -> None:
    inject_css()
    st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "icon.svg"))
    try:
        ctx = _context()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось запустить систему: {exc}")
        st.stop()

    user = current_user(ctx)
    if user is None or user.must_change_password:
        # до входа доступна только одна скрытая страница — меню разделов не показывается
        def gate() -> None:
            if user is None:
                login_screen(ctx)
            else:
                forced_change_screen(ctx, user)

        gate.__name__ = "login"
        st.navigation([st.Page(gate, title="Вход", url_path="login")], position="hidden").run()
        return
    st.session_state["szm_user"] = user  # для страниц: кто работает и с какой ролью

    menu, pages = {}, {}
    for section, items in MENU.items():
        allowed = [it for it in items if can_open(user.role, it[0])]
        if not allowed:
            continue
        menu[section] = []
        for key, render, title, icon in allowed:
            page = _page(ctx, key, render, title, icon, default=key == "dashboard")
            menu[section].append(page)
            pages[key] = page
    register_pages(pages)
    nav = st.navigation(menu)
    sidebar_user_block(ctx, user)
    st.sidebar.markdown(
        f'<div class="szm-side-note">Версия {__version__} · исследовательский прототип, Кейс 3'
        "<br><br>Биометрия обрабатывается только при письменном согласии сотрудника. "
        "Решение системы не является основанием для санкций без проверки оператором.</div>",
        unsafe_allow_html=True,
    )
    nav.run()


main()
