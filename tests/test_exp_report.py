"""«Эксперименты» → «План, результаты и отчёт»: таблицы экспериментов и методов, результаты из JSON,
выгрузка в PDF, Word и Excel."""

from __future__ import annotations

import io
import json
import struct
import zipfile
from xml.etree import ElementTree as ET

import pytest

from src.core.settings import Settings
from src.reports.charts import metrics_png
from src.reports.docx import to_docx
from src.reports.model import Chart, Heading, Paragraph, Report, Table, format_cell
from src.reports.pdf import _text_w, _wrap, to_pdf
from src.reports.xlsx import to_xlsx
from src.ui.views.common import METHODS_RU, STRATEGIES_RU, TRACKERS_RU
from src.ui.views.exp_plan import (
    EXPERIMENTS,
    build_report,
    experiment_results,
    last_run,
    method_tables,
    overview_rows,
)


def _settings(**zones) -> Settings:
    s = Settings()
    return s.model_copy(update={"zones": s.zones.model_copy(update=zones)}) if zones else s


def test_overview_lists_all_experiments(tmp_path):
    rows = overview_rows(tmp_path)
    assert [r[0] for r in rows] == [str(i) for i in range(1, 9)] == [e.num for e in EXPERIMENTS]
    assert all(r[-1] == "не запускался" for r in rows)
    assert last_run(None, "compare_zones") == "не запускался"


@pytest.mark.parametrize("method", list(METHODS_RU))
def test_current_methods_highlighted(method):
    s = _settings(method=method)
    tables = {t.num: t for t in method_tables(s)}
    # выделена ровно та строка, которую система использует сейчас
    zone = tables["1"]
    assert [zone.rows[i][0] for i in zone.current] == [METHODS_RU[method]]
    assert zone.rows[next(iter(zone.current))][-1] == "используется сейчас"
    assert [tables["2"].rows[i][0] for i in tables["2"].current] == [
        TRACKERS_RU[s.tracking.algorithm]
    ]
    assert [tables["4"].rows[i][0] for i in tables["4"].current] == [
        STRATEGIES_RU[s.recognition.strategy]
    ]
    assert len(tables["3"].current) == 1
    assert len(tables["8"].current) == 1  # RTMDet-tiny по умолчанию


def _write(dir_, name, data):
    (dir_ / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_results_from_json(tmp_path):
    zone_rows = [
        {"method": m, "threshold_s": th, "precision": 0.8, "recall": 0.5, "f1": 0.6,
         "false_events": 3, "latency_s": 2.5}
        for m in ("center", "bottom_center")
        for th in (1.0, 3.0)
    ]  # fmt: skip
    _write(
        tmp_path,
        "compare_zones",
        {"created_at": "2026-12-05T10:00:00", "data_kind": "demo", "status": "ok",
         "main_threshold_s": 3.0, "summary": zone_rows},
    )  # fmt: skip
    _write(
        tmp_path,
        "compare_faces",
        {"created_at": "2026-12-05T11:00:00", "data_kind": "real", "status": "ok",
         "summary": [
             {"model": "sface", "tar_far1": 0.95, "rank1": 0.9, "embed_ms": 9.0, "status": "ok"},
             {"model": "dlib", "status": "unavailable: нет пакета"},
         ]},
    )  # fmt: skip
    res = {r.num: r for r in experiment_results(_settings(method="bottom_center"), tmp_path)}
    assert set(res) == {"1", "3", "5"}
    assert len(res["1"].labels) == 2  # только основной порог 3 с
    assert res["5"].labels == ["1 с", "3 с"]  # пороги — для метода системы
    assert "bottom_center" not in res["5"].title and "Нижняя середина" in res["5"].title
    assert res["1"].warning.startswith("Демо-набор")
    assert res["3"].labels == ["SFace"]  # недоступная модель без цифр не показывается
    assert [m.key for m in res["3"].metrics] == ["tar_far1", "rank1", "embed_ms"]
    assert "05.12.2026 11:00" in res["3"].meta and "реальные" in res["3"].meta


def test_format_cell():
    assert format_cell(0.9583, "pct") == "95,8 %"
    assert format_cell(3.934, "num") == "3,93"
    assert format_cell(12345, "int") == "12 345"
    assert format_cell(None, "num") == "—"
    assert format_cell("текст", "pct") == "текст"


def test_wrap_respects_width():
    text = "сопоставляет рамки соседних кадров по перекрытию в три прохода и предсказывает движение"
    for line in _wrap(text, 1.5, 8):
        assert _text_w(line, 8) <= 1.5 or " " not in line
    assert _wrap("Отказоустойчивость", 0.3, 8) == ["Отказоустойчивость"]  # слово не рвётся


def _report() -> Report:
    png = metrics_png(["A", "B"], [("Точность", [0.9, None])], [("FPS", [20.0, 15.5])])
    assert png and png[:8] == b"\x89PNG\r\n\x1a\n"
    t = Table(
        "Таблица",
        ["Метод", "Доля", "Число", "Штук"],
        [["Первый & <второй>", 0.5, 1.25, 3], ["Второй", None, "—", 4]],
        ["text", "pct", "num", "int"],
        highlight={0},
        note="Пояснение",
    )
    return Report(
        "Отчёт",
        "Подзаголовок",
        [Heading("Раздел"), Paragraph("Абзац текста."), t, Heading("Под", 2), Chart("", png)],
        sheets={"Лист: один/два": [t], "Второй": [t, t]},
    )


def test_xlsx_is_valid_workbook():
    data = to_xlsx(_report())
    z = zipfile.ZipFile(io.BytesIO(data))
    names = z.namelist()
    assert {"[Content_Types].xml", "xl/workbook.xml", "xl/styles.xml"} <= set(names)
    for n in names:
        if n.endswith(".xml") or n.endswith(".rels"):
            ET.fromstring(z.read(n))  # все части — корректный XML
    wb = z.read("xl/workbook.xml").decode()
    assert 'name="Лист  один два"' in wb  # недопустимые в Excel символы заменены
    sheet = z.read("xl/worksheets/sheet1.xml").decode()
    assert "<v>0.5</v>" in sheet and "<v>3</v>" in sheet  # числа — числами
    assert "Первый &amp; &lt;второй&gt;" in sheet


def test_docx_is_valid_document():
    data = to_docx(_report())
    z = zipfile.ZipFile(io.BytesIO(data))
    doc = z.read("word/document.xml")
    ET.fromstring(doc)
    ET.fromstring(z.read("word/styles.xml"))
    ET.fromstring(z.read("word/_rels/document.xml.rels"))
    text = doc.decode()
    assert "Heading1" in text and "Heading2" in text and 'w:orient="landscape"' in text
    assert "50,0 %" in text and "E2EFDA" in text  # доля в процентах, выделенная строка
    png = z.read("word/media/chart1.png")
    assert struct.unpack(">II", png[16:24])[0] > 0


def test_pdf_is_generated():
    data = to_pdf(_report())
    assert data.startswith(b"%PDF") and b"/Type /Page" in data


def test_full_report_builds(tmp_path):
    rep = build_report(Settings(), tmp_path)  # без результатов — только план и методы
    assert set(rep.sheets) == {"План", "Методы", "Результаты"}
    assert len(rep.sheets["Методы"]) == 8
    assert any(isinstance(b, Paragraph) and "ещё не запускались" in b.text for b in rep.blocks)
    assert to_docx(rep) and to_xlsx(rep)
