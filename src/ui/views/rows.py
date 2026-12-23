"""Таблица из строк с пиктограммами «Изменить» и «Удалить» в каждой строке (справочники).

Оформление — CSS ``TABLE_CSS`` (подключается в ``common.inject_css``): рамка, ячейки с границами,
шапка с фоном; текст переносится внутри ячейки, высота строки — по самой высокой ячейке.

    with rows.table("cameras"):
        rows.header(WIDTHS, TITLES)
        for item in items:
            r = rows.row(WIDTHS)
            r[0].markdown(...)
            edit, delete = rows.actions(r[-1], f"cam_{item.id}", "камеру")
"""

from __future__ import annotations

import streamlit as st

PREFIX = "szmtbl_"  # ключ контейнера таблицы → CSS-класс st-key-szmtbl_<имя>

TABLE_CSS = f"""
/* таблицы справочников (src/ui/views/rows.py) */
/* Настоящая таблица на CSS-сетке: колонки (их доли задаёт header()) общие для всех строк
   (subgrid), поэтому ширина колонки учитывает самое длинное слово во всех её ячейках —
   слова не разрываются, колонки шапки и строк совпадают. Не помещается — прокрутка вбок. */
[class*="st-key-{PREFIX}"] {{
  display: grid !important; gap: 0 !important; border: 1px solid #D3DCE8;
  border-radius: 0.6rem; overflow-x: auto; overflow-y: hidden; background: #FFFFFF;
}}
[class*="st-key-{PREFIX}"] > [data-testid="stLayoutWrapper"],
[class*="st-key-{PREFIX}"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {{
  display: grid !important; grid-template-columns: subgrid; grid-column: 1 / -1;
  gap: 0 !important; width: auto !important; min-width: 0;
}}
[class*="st-key-{PREFIX}"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {{
  border-bottom: 1px solid #D3DCE8;
}}
[class*="st-key-{PREFIX}"] > [data-testid="stLayoutWrapper"]:last-child > [data-testid="stHorizontalBlock"] {{
  border-bottom: none;
}}
[class*="st-key-{PREFIX}"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"]
  > [data-testid="stColumn"] {{
  padding: 0.5rem 0.65rem; border-right: 1px solid #E3E9F1;
  display: flex; flex-direction: column; justify-content: center;
  width: auto !important; flex: none !important; min-width: min-content;
}}
/* содержимое ячейки не сжимается: высота строки — по самой высокой ячейке */
[class*="st-key-{PREFIX}"] [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{
  flex: 0 0 auto !important; height: auto !important;
}}
[class*="st-key-{PREFIX}"] [data-testid="stColumn"] [data-testid="stElementContainer"],
[class*="st-key-{PREFIX}"] [data-testid="stColumn"] [data-testid="stMarkdown"] > div {{
  flex-shrink: 0 !important; height: auto !important;
}}
[class*="st-key-{PREFIX}"] [data-testid="stColumn"] [data-testid="stMarkdown"] > div {{
  display: block !important;
}}
/* у Streamlit текст имеет отступ снизу −1rem: из-за него вторая строка заезжала на линию */
[class*="st-key-{PREFIX}"] [data-testid="stMarkdownContainer"] {{
  margin: 0 !important; word-break: normal !important;
}}
/* последняя колонка — пиктограммы ✏️ 🗑 в один ряд, ширина постоянная */
[class*="st-key-{PREFIX}"] > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"]
  > [data-testid="stColumn"]:last-child {{
  border-right: none; padding-left: 0.4rem; padding-right: 0.4rem;
}}
[class*="st-key-{PREFIX}"] [data-testid="stColumn"]:last-child [data-testid="stHorizontalBlock"],
[class*="st-key-{PREFIX}"] [data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"]
  > [data-testid="stLayoutWrapper"] > div {{
  flex-wrap: nowrap !important; gap: 0.35rem !important;
}}
/* шапка */
[class*="st-key-{PREFIX}"] > [data-testid="stLayoutWrapper"]:first-child > [data-testid="stHorizontalBlock"] {{
  background: #E7EEF8;
}}
[class*="st-key-{PREFIX}"] > [data-testid="stLayoutWrapper"]:first-child p {{
  font-weight: 650; font-size: 1rem; color: #000;
  overflow-wrap: normal !important; word-break: keep-all; hyphens: none;
}}
/* чередование строк */
[class*="st-key-{PREFIX}"] > [data-testid="stLayoutWrapper"]:nth-child(odd):not(:first-child)
  > [data-testid="stHorizontalBlock"] {{
  background: #F7F9FC;
}}
[class*="st-key-{PREFIX}"] [data-testid="stMarkdownContainer"] p {{
  margin: 0; overflow-wrap: break-word; word-break: normal !important; line-height: 1.4;
}}
[class*="st-key-{PREFIX}"] .stButton button {{ padding: 0.3rem 0.55rem; min-height: 2.1rem; }}
"""


def table(name: str):
    """Контейнер таблицы: ``with rows.table("cameras"): ...``"""
    return st.container(key=f"{PREFIX}{name}", gap=None)


def grid_template(widths: list[float], titles: list[str]) -> str:
    """Колонки сетки: доля ширины из ``widths``, но не уже самого длинного слова в колонке.
    Колонка без заголовка в конце (пиктограммы) — по содержимому."""
    tracks = [f"minmax(min-content, {w}fr)" for w in widths]
    if titles and not titles[-1]:
        tracks[-1] = "max-content"
    return " ".join(tracks)


def header(widths: list[float], titles: list[str]) -> None:
    """Шапка таблицы; задаёт колонки сетки всей таблицы (метка в первой ячейке + ``:has``)."""
    mark = f"szm-h-{abs(hash((tuple(widths), tuple(titles)))) % 10**8}"
    rules = (
        f'[class*="st-key-{PREFIX}"]:has(.{mark}) '
        f"{{grid-template-columns: {grid_template(widths, titles)};}}"
    )
    cols = st.columns(widths, gap=None)
    for i, (col, title) in enumerate(zip(cols, titles, strict=True)):
        lead = f'<style>{rules}</style>\n\n<span class="{mark}"></span>' if i == 0 else ""
        col.markdown(f"{lead}{title or '&nbsp;'}", unsafe_allow_html=True)


def row(widths: list[float]) -> list:
    """Колонки очередной строки таблицы."""
    return st.columns(widths, gap=None)


def actions(
    col, key: str, what: str, on_edit=None, with_delete: bool = True, edit_help: str | None = None
) -> tuple[bool, bool]:
    """Пиктограммы ✏️ и 🗑 в ячейке строки; возвращает (изменить, удалить).

    ``on_edit`` — функция, вызываемая по ✏️ до перерисовки страницы (например, выбрать запись
    в списке выше по странице). ``with_delete=False`` — только ✏️ (например, внутри окна)."""
    with col, st.container(horizontal=True, gap="small"):
        edit = st.button(
            "",
            key=f"{key}_edit",
            icon=":material/edit:",
            help=edit_help or f"Изменить {what}",
            on_click=on_edit,
        )
        delete = with_delete and st.button(
            "", key=f"{key}_del", icon=":material/delete:", help=f"Удалить {what}"
        )
    return edit, bool(delete)
