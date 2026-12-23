"""Word (.docx, Office Open XML) средствами стандартной библиотеки: альбомный A4, заголовки со
стилями «Заголовок 1/2» (видны в навигации Word), таблицы с рамками и повторяемой шапкой,
выделенные строки — зелёной заливкой, графики — PNG."""

from __future__ import annotations

import io
import struct
import zipfile
from xml.sax.saxutils import escape

from src.reports.model import Chart, Heading, Paragraph, Report, Table, format_cell

PAGE_W, PAGE_H, MARGIN = 16838, 11906, 1021  # A4 альбомный, поля 1,8 см (в twip)
CONTENT_W = PAGE_W - 2 * MARGIN
EMU_PER_INCH = 914400

NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)

STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles {NS}>
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial" w:eastAsia="Arial"/><w:color w:val="000000"/><w:sz w:val="20"/><w:szCs w:val="20"/><w:lang w:val="ru-RU"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="80" w:line="264" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="0" w:after="120"/></w:pPr><w:rPr><w:b/><w:sz w:val="36"/><w:szCs w:val="36"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="280" w:after="120"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="30"/><w:szCs w:val="30"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="80"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="17"/><w:szCs w:val="17"/></w:rPr></w:style>
</w:styles>"""


def _t(text: str) -> str:
    return f'<w:t xml:space="preserve">{escape(text)}</w:t>'


def _para(text: str, style: str | None = None, bold: bool = False, italic: bool = False) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    rpr = "<w:rPr>" + ("<w:b/>" if bold else "") + ("<w:i/>" if italic else "") + "</w:rPr>"
    return f"<w:p>{ppr}<w:r>{rpr if (bold or italic) else ''}{_t(text)}</w:r></w:p>"


def _col_widths(t: Table) -> list[int]:
    """Ширины колонок пропорционально длине текста; длинное слово не разрывается."""
    weights = []
    for c, name in enumerate(t.columns):
        texts = [name] + [format_cell(r[c] if c < len(r) else None, t.fmt(c)) for r in t.rows]
        longest_word = max((len(w) for s in texts for w in s.split()), default=4)
        avg = sum(len(s) for s in texts) / max(1, len(texts))
        weights.append(max(longest_word * 1.1, min(avg, 45), 4))
    total = sum(weights)
    widths = [int(CONTENT_W * w / total) for w in weights]
    widths[-1] += CONTENT_W - sum(widths)
    return widths


def _cell(text: str, width: int, fill: str | None, bold: bool, right: bool) -> str:
    shd = f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>' if fill else ""
    jc = '<w:jc w:val="right"/>' if right else ""
    rpr = "<w:rPr><w:b/></w:rPr>" if bold else ""
    return (
        f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shd}</w:tcPr>'
        f'<w:p><w:pPr><w:pStyle w:val="TableText"/>{jc}</w:pPr><w:r>{rpr}{_t(text)}</w:r></w:p></w:tc>'
    )


def _table(t: Table) -> str:
    widths = _col_widths(t)
    border = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="8C8C8C"/>'
    borders = "".join(
        border.format(s) for s in ("top", "left", "bottom", "right", "insideH", "insideV")
    )
    out = [
        f'<w:tbl><w:tblPr><w:tblW w:w="{CONTENT_W}" w:type="dxa"/>'
        f'<w:tblLayout w:type="fixed"/><w:tblBorders>{borders}</w:tblBorders>'
        '<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
        '<w:bottom w:w="40" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
        "</w:tblPr><w:tblGrid>"
        + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        + "</w:tblGrid>",
        "<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>"
        + "".join(
            _cell(n, w, "D9E2F3", True, False) for n, w in zip(t.columns, widths, strict=False)
        )
        + "</w:tr>",
    ]
    for i, row in enumerate(t.rows):
        fill = "E2EFDA" if i in t.highlight else None
        cells = []
        for c, w in enumerate(widths):
            v = row[c] if c < len(row) else None
            fmt = t.fmt(c)
            cells.append(
                _cell(format_cell(v, fmt), w, fill, False, fmt != "text" and not isinstance(v, str))
            )
        out.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(cells) + "</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def _png_size(png: bytes) -> tuple[int, int]:
    if png[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("ожидается PNG")
    return struct.unpack(">II", png[16:24])


def _image(rid: str, idx: int, chart: Chart) -> str:
    w_px, h_px = _png_size(chart.png)
    width_in = min(chart.width_in, CONTENT_W / 1440)
    cx = int(width_in * EMU_PER_INCH)
    cy = int(cx * h_px / w_px)
    name = escape(chart.title)
    return (
        '<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{idx}" name="{name}" descr="{name}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{idx}" name="chart{idx}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
        "</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )


def to_docx(report: Report) -> bytes:
    body = [_para(report.title, "Title")]
    if report.subtitle:
        body.append(_para(report.subtitle))
    images: list[bytes] = []
    for b in report.blocks:
        if isinstance(b, Heading):
            body.append(_para(b.text, "Heading1" if b.level <= 1 else "Heading2"))
        elif isinstance(b, Paragraph):
            body.append(_para(b.text))
        elif isinstance(b, Table):
            if b.title:
                body.append(
                    f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120"/></w:pPr>'
                    f"<w:r><w:rPr><w:b/></w:rPr>{_t(b.title)}</w:r></w:p>"
                )
            body.append(_table(b))
            body.append(
                _para(b.note, italic=True)
                if b.note
                else '<w:p><w:pPr><w:spacing w:after="0"/></w:pPr></w:p>'
            )
        elif isinstance(b, Chart):
            images.append(b.png)
            if b.title:
                body.append(
                    f"<w:p><w:pPr><w:keepNext/></w:pPr><w:r><w:rPr><w:b/></w:rPr>{_t(b.title)}</w:r></w:p>"
                )
            body.append(_image(f"rIdImg{len(images)}", len(images), b))
    sect = (
        f'<w:sectPr><w:pgSz w:w="{PAGE_W}" w:h="{PAGE_H}" w:orient="landscape"/>'
        f'<w:pgMar w:top="{MARGIN}" w:right="{MARGIN}" w:bottom="{MARGIN}" w:left="{MARGIN}" '
        'w:header="567" w:footer="567" w:gutter="0"/></w:sectPr>'
    )
    document = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>'
        + "".join(body)
        + sect
        + "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            "</Types>",
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            "</Relationships>",
        )
        z.writestr(
            "word/_rels/document.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            + "".join(
                f'<Relationship Id="rIdImg{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/chart{i + 1}.png"/>'
                for i in range(len(images))
            )
            + "</Relationships>",
        )
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/document.xml", document)
        for i, png in enumerate(images):
            z.writestr(f"word/media/chart{i + 1}.png", png)
    return buf.getvalue()
