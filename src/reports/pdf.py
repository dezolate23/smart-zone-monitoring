"""PDF средствами matplotlib (без дополнительных пакетов): альбомный A4, шрифт DejaVu Sans
(кириллица), заголовки, абзацы, таблицы с переносом текста и повтором шапки на новой странице,
графики PNG. Вёрстка простая — сверху вниз, новая страница при нехватке места."""

from __future__ import annotations

import io
from functools import lru_cache

import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure  # без pyplot: безопасно при нескольких сессиях Streamlit
from matplotlib.font_manager import FontProperties, findfont, get_font
from matplotlib.patches import Rectangle

from src.reports.model import Chart, Heading, Paragraph, Report, Table, format_cell

PAGE_W, PAGE_H = 11.69, 8.27  # A4 альбомный, дюймы
MARGIN = 0.55
CONTENT_W = PAGE_W - 2 * MARGIN
FONT = "DejaVu Sans"
HEAD_FILL, HIGHLIGHT_FILL, EDGE = "#D9E2F3", "#E2EFDA", "#8C8C8C"
_FONT_FILES = {
    False: findfont(FontProperties(family=FONT)),
    True: findfont(FontProperties(family=FONT, weight="bold")),
}


@lru_cache(maxsize=50000)
def _word_w(word: str, size: float, bold: bool) -> float:
    """Ширина слова в дюймах — по метрикам шрифта FreeType (как при отрисовке, но без неё)."""
    if not word:
        return 0.0
    font = get_font(_FONT_FILES[bold])
    font.set_size(size, 72)
    font.set_text(word, 0.0)
    return font.get_width_height()[0] / 64 / 72


def _text_w(text: str, size: float, bold: bool = False) -> float:
    """Ширина строки: сумма ширин слов и пробелов (быстро — слова измеряются один раз)."""
    words = text.split(" ")
    return sum(_word_w(w, size, bold) for w in words) + (len(words) - 1) * _word_w(" ", size, bold)


def _wrap(text: str, width_in: float, size: float, bold: bool = False) -> list[str]:
    """Перенос по словам с точным измерением ширины; слово длиннее строки не разрывается."""
    space = _word_w(" ", size, bold)
    lines: list[str] = []
    for part in str(text).split("\n"):
        cur, cur_w = "", 0.0
        for word in part.split(" "):
            ww = _word_w(word, size, bold)
            if cur and cur_w + space + ww > width_in:
                lines.append(cur)
                cur, cur_w = word, ww
            elif cur:
                cur, cur_w = f"{cur} {word}", cur_w + space + ww
            else:
                cur, cur_w = word, ww
        lines.append(cur)
    return lines


class _Writer:
    def __init__(self, pdf: PdfPages, title: str):
        self.pdf = pdf
        self.title = title
        self.page = 0
        self.fig = None
        self.ax = None
        self.y = 0.0

    # ---------- страницы ----------
    def new_page(self) -> None:
        self.finish_page()
        self.page += 1
        self.fig = Figure(figsize=(PAGE_W, PAGE_H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, PAGE_W)
        self.ax.set_ylim(0, PAGE_H)
        self.ax.axis("off")
        self.ax.text(
            PAGE_W - MARGIN, 0.3, f"{self.title} · стр. {self.page}",
            ha="right", va="bottom", fontsize=7, family=FONT, color="black",
        )  # fmt: skip
        self.y = PAGE_H - MARGIN

    def finish_page(self) -> None:
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            self.fig = None

    def need(self, h: float) -> None:
        if self.fig is None or self.y - h < MARGIN:
            self.new_page()

    # ---------- элементы ----------
    def text(self, text: str, size: float, bold: bool = False, italic: bool = False, gap=0.06):
        lines = _wrap(text, CONTENT_W, size, bold)
        line_h = size * 1.35 / 72
        for line in lines:
            self.need(line_h)
            self.ax.text(
                MARGIN, self.y, line, fontsize=size, family=FONT, va="top", color="black",
                weight="bold" if bold else "normal", style="italic" if italic else "normal",
            )  # fmt: skip
            self.y -= line_h
        self.y -= gap

    def table(self, t: Table, size: float = 7.2) -> None:
        ncol = len(t.columns)
        cells = [
            [format_cell(r[c] if c < len(r) else None, t.fmt(c)) for c in range(ncol)]
            for r in t.rows
        ]
        pad = 0.05
        line_h = size * 1.3 / 72
        # ширины: не меньше самого длинного слова, остаток — пропорционально длине текста
        min_w, want_w = [], []
        for c in range(ncol):
            words = [(w, True) for w in t.columns[c].split()] + [
                (w, False) for row in cells for w in row[c].split()
            ]
            min_w.append(max((_text_w(w, size, b) for w, b in words), default=0.3) + 2 * pad + 0.02)
            full = [_text_w(t.columns[c], size, True)] + [_text_w(row[c], size) for row in cells]
            want_w.append(min(3.4, max(full, default=0.3) + 2 * pad))
        want_w = [max(a, b) for a, b in zip(min_w, want_w, strict=True)]
        if sum(want_w) <= CONTENT_W:
            widths = [w * CONTENT_W / sum(want_w) for w in want_w]
        elif sum(min_w) >= CONTENT_W:
            widths = [w * CONTENT_W / sum(min_w) for w in min_w]
        else:
            extra = CONTENT_W - sum(min_w)
            slack = [b - a for a, b in zip(min_w, want_w, strict=True)]
            widths = [a + extra * s / sum(slack) for a, s in zip(min_w, slack, strict=True)]

        def row_lines(row: list[str], sz: float, bold: bool = False) -> list[list[str]]:
            return [
                _wrap(txt, max(0.2, w - 2 * pad), sz, bold)
                for txt, w in zip(row, widths, strict=False)
            ]

        def draw_row(
            lines: list[list[str]], fill: str | None, bold: bool, right: list[bool]
        ) -> None:
            h = max(len(x) for x in lines) * line_h + 2 * pad
            x = MARGIN
            for c, (ls, w) in enumerate(zip(lines, widths, strict=False)):
                self.ax.add_patch(
                    Rectangle(
                        (x, self.y - h), w, h, facecolor=fill or "white", edgecolor=EDGE, lw=0.5
                    )
                )
                for k, line in enumerate(ls):
                    self.ax.text(
                        x + (w - pad if right[c] else pad), self.y - pad - k * line_h, line,
                        fontsize=size, family=FONT, va="top", ha="right" if right[c] else "left",
                        weight="bold" if bold else "normal", color="black",
                    )  # fmt: skip
                x += w
            self.y -= h

        head = row_lines(t.columns, size, bold=True)
        head_h = max(len(x) for x in head) * line_h + 2 * pad
        first_h = max(len(x) for x in row_lines(cells[0], size)) * line_h + 2 * pad if cells else 0
        no_right = [False] * ncol
        # название, шапка и первая строка — на одной странице
        self.need((0.28 if t.title else 0) + head_h + first_h)
        if t.title:
            self.text(t.title, 9.5, bold=True, gap=0.03)
        draw_row(head, HEAD_FILL, True, no_right)
        for i, row in enumerate(cells):
            lines = row_lines(row, size)
            h = max(len(x) for x in lines) * line_h + 2 * pad
            if self.y - h < MARGIN:  # перенос на новую страницу с повтором шапки
                self.new_page()
                draw_row(head, HEAD_FILL, True, no_right)
            right = [t.fmt(c) != "text" and not isinstance(t.rows[i][c], str) for c in range(ncol)]
            draw_row(lines, HIGHLIGHT_FILL if i in t.highlight else None, False, right)
        self.y -= 0.08
        if t.note:
            self.text(t.note, 7.5, italic=True)
        self.y -= 0.1

    def chart(self, c: Chart) -> None:
        img = mpimg.imread(io.BytesIO(c.png), format="png")
        h_px, w_px = img.shape[:2]
        w = min(c.width_in, CONTENT_W)
        h = w * h_px / w_px
        if h > PAGE_H - 2 * MARGIN - 0.4:
            h = PAGE_H - 2 * MARGIN - 0.4
            w = h * w_px / h_px
        title_h = 0.25 if c.title else 0
        self.need(h + title_h)
        if c.title:
            self.text(c.title, 9.5, bold=True, gap=0.02)
        x0 = MARGIN + (CONTENT_W - w) / 2
        self.ax.imshow(img, extent=(x0, x0 + w, self.y - h, self.y), aspect="auto", zorder=1)
        self.ax.set_xlim(0, PAGE_W)
        self.ax.set_ylim(0, PAGE_H)
        self.y -= h + 0.15


def to_pdf(report: Report) -> bytes:
    buf = io.BytesIO()
    with PdfPages(buf, metadata={"Title": report.title, "Creator": "Контроль опасных зон"}) as pdf:
        w = _Writer(pdf, report.title)
        w.new_page()
        w.text(report.title, 18, bold=True, gap=0.05)
        if report.subtitle:
            w.text(report.subtitle, 9.5, gap=0.15)
        for b in report.blocks:
            if isinstance(b, Heading):
                size = 14 if b.level <= 1 else 11.5
                # заголовок не остаётся один внизу страницы; у раздела результатов (уровень 2)
                # таблица и график под ним помещаются на одну страницу
                w.need(0.9 if b.level <= 1 else 4.4)
                w.y -= 0.08
                w.text(b.text, size, bold=True, gap=0.05)
            elif isinstance(b, Paragraph):
                w.text(b.text, 9)
            elif isinstance(b, Table):
                w.table(b)
            elif isinstance(b, Chart):
                w.chart(b)
        w.finish_page()
    return buf.getvalue()
