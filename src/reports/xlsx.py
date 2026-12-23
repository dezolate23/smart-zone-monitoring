"""Excel (.xlsx, Office Open XML) средствами стандартной библиотеки: листы с таблицами друг под
другом, жирная шапка с заливкой, рамки, перенос текста, доли — в формате «0,0 %», выделенные строки —
зелёной заливкой. Числа записываются числами, поэтому в Excel их можно сортировать и считать."""

from __future__ import annotations

import io
import re
import zipfile
from xml.sax.saxutils import escape

from src.reports.model import Report, Table

# индексы стилей ячеек (cellXfs в styles.xml); 8 и 9 — запасные
S_DEFAULT, S_HEAD, S_TEXT, S_PCT, S_NUM, S_INT, S_TITLE, S_NOTE = range(8)
FORMAT_STYLE = {"text": S_TEXT, "pct": S_PCT, "num": S_NUM, "int": S_INT}

STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<numFmts count="2"><numFmt numFmtId="164" formatCode="0.0%"/><numFmt numFmtId="165" formatCode="0.00"/></numFmts>
<fonts count="4">
<font><sz val="10"/><color rgb="FF000000"/><name val="Arial"/></font>
<font><b/><sz val="10"/><color rgb="FF000000"/><name val="Arial"/></font>
<font><b/><sz val="13"/><color rgb="FF000000"/><name val="Arial"/></font>
<font><i/><sz val="9"/><color rgb="FF000000"/><name val="Arial"/></font>
</fonts>
<fills count="4">
<fill><patternFill patternType="none"/></fill>
<fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFD9E2F3"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFE2EFDA"/></patternFill></fill>
</fills>
<borders count="2">
<border><left/><right/><top/><bottom/><diagonal/></border>
<border><left style="thin"><color rgb="FF8C8C8C"/></left><right style="thin"><color rgb="FF8C8C8C"/></right><top style="thin"><color rgb="FF8C8C8C"/></top><bottom style="thin"><color rgb="FF8C8C8C"/></bottom><diagonal/></border>
</borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="14">
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
<xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment vertical="top"/></xf>
<xf numFmtId="165" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment vertical="top"/></xf>
<xf numFmtId="1" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1" applyAlignment="1"><alignment vertical="top"/></xf>
<xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1"/>
<xf numFmtId="0" fontId="3" fillId="0" borderId="0" xfId="0" applyFont="1"/>
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
<xf numFmtId="0" fontId="0" fillId="3" borderId="1" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>
<xf numFmtId="164" fontId="0" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFill="1" applyBorder="1"/>
<xf numFmtId="165" fontId="0" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFill="1" applyBorder="1"/>
<xf numFmtId="1" fontId="0" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFill="1" applyBorder="1"/>
</cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""
# те же стили с зелёной заливкой — для выделенных строк
HIGHLIGHT_STYLE = {S_TEXT: 10, S_PCT: 11, S_NUM: 12, S_INT: 13}

_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _col(n: int) -> str:
    s = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _str_cell(ref: str, text: str, style: int) -> str:
    t = escape(_ILLEGAL.sub("", text))
    return f'<c r="{ref}" t="inlineStr" s="{style}"><is><t xml:space="preserve">{t}</t></is></c>'


def _sheet_xml(tables: list[Table]) -> str:
    rows_xml: list[str] = []
    widths: dict[int, float] = {}
    r = 1

    def width(col: int, text: str) -> None:
        longest = max((len(w) for w in text.split()), default=0)
        widths[col] = max(widths.get(col, 8), min(60, max(len(text) * 0.6, longest + 2)))

    for t in tables:
        rows_xml.append(f'<row r="{r}">{_str_cell(f"A{r}", t.title, S_TITLE)}</row>')
        r += 1
        cells = []
        for c, name in enumerate(t.columns):
            cells.append(_str_cell(f"{_col(c)}{r}", name, S_HEAD))
            width(c, name)
        rows_xml.append(f'<row r="{r}">{"".join(cells)}</row>')
        r += 1
        for i, row in enumerate(t.rows):
            cells = []
            for c, value in enumerate(row):
                ref = f"{_col(c)}{r}"
                style = FORMAT_STYLE[t.fmt(c)]
                if isinstance(value, bool) or value is None or isinstance(value, str):
                    text = (
                        ""
                        if value is None
                        else ("да" if value is True else "нет" if value is False else value)
                    )
                    style = S_TEXT
                    if i in t.highlight:
                        style = HIGHLIGHT_STYLE[style]
                    cells.append(_str_cell(ref, text or "—", style))
                    width(c, text)
                else:
                    if i in t.highlight:
                        style = HIGHLIGHT_STYLE[style]
                    cells.append(f'<c r="{ref}" s="{style}"><v>{float(value):.10g}</v></c>')
                    width(c, f"{value:.4g}")
            rows_xml.append(f'<row r="{r}">{"".join(cells)}</row>')
            r += 1
        if t.note:
            rows_xml.append(f'<row r="{r}">{_str_cell(f"A{r}", t.note, S_NOTE)}</row>')
            r += 1
        r += 1  # пустая строка между таблицами
    cols = "".join(
        f'<col min="{c + 1}" max="{c + 1}" width="{w:.1f}" customWidth="1"/>'
        for c, w in sorted(widths.items())
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        + (f"<cols>{cols}</cols>" if cols else "")
        + f"<sheetData>{''.join(rows_xml)}</sheetData></worksheet>"
    )


def _sheet_name(name: str, used: set[str]) -> str:
    base = re.sub(r"[\[\]:*?/\\]", " ", name).strip()[:31] or "Лист"
    out, k = base, 2
    while out.lower() in used:
        suffix = f" {k}"
        out, k = base[: 31 - len(suffix)] + suffix, k + 1
    used.add(out.lower())
    return out


def to_xlsx(report: Report) -> bytes:
    sheets = report.sheets or {"Отчёт": [b for b in report.blocks if isinstance(b, Table)]}
    used: set[str] = set()
    names = [_sheet_name(n, used) for n in sheets]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            + "".join(
                f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                for i in range(len(names))
            )
            + "</Types>",
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>",
        )
        z.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            + "".join(
                f'<sheet name="{escape(n, {chr(34): "&quot;"})}" sheetId="{i + 1}" r:id="rId{i + 1}"/>'
                for i, n in enumerate(names)
            )
            + "</sheets></workbook>",
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(
                f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i + 1}.xml"/>'
                for i in range(len(names))
            )
            + f'<Relationship Id="rId{len(names) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            "</Relationships>",
        )
        z.writestr("xl/styles.xml", STYLES)
        for i, tables in enumerate(sheets.values()):
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml", _sheet_xml(tables))
    return buf.getvalue()
