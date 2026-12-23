"""Содержимое отчёта: заголовки, абзацы, таблицы и графики — общее для PDF, Word и Excel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# формат колонки: текст, доля (показывается в %), дробное число, целое
ColumnFormat = Literal["text", "pct", "num", "int"]
Cell = str | float | int | None


@dataclass
class Table:
    title: str
    columns: list[str]
    rows: list[list[Cell]]
    formats: list[ColumnFormat] | None = None  # по умолчанию — всё текст
    highlight: set[int] = field(default_factory=set)  # строки, выделенные зелёным
    note: str = ""  # пояснение под таблицей

    def fmt(self, col: int) -> ColumnFormat:
        return self.formats[col] if self.formats and col < len(self.formats) else "text"


@dataclass
class Chart:
    title: str
    png: bytes
    width_in: float = 9.0  # ширина на странице, дюймы


@dataclass
class Heading:
    text: str
    level: int = 1


@dataclass
class Paragraph:
    text: str


Block = Heading | Paragraph | Table | Chart


@dataclass
class Report:
    title: str
    subtitle: str
    blocks: list[Block]
    # листы Excel: название листа → таблицы на нём (друг под другом)
    sheets: dict[str, list[Table]] = field(default_factory=dict)


def format_cell(value: Cell, fmt: ColumnFormat) -> str:
    """Текст ячейки для PDF и Word: десятичная запятая, доли — в процентах."""
    if value is None or value == "":
        return "—"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "да" if value else "нет"
    if fmt == "pct":
        return f"{float(value) * 100:.1f}".replace(".", ",") + " %"
    if fmt == "int":
        return f"{int(round(float(value))):,}".replace(",", " ")
    v = float(value)
    text = f"{v:.2f}" if abs(v) < 1000 else f"{v:,.0f}".replace(",", " ")
    return text.replace(".", ",")
