"""«Эксперименты» → «План экспериментов»: какие эксперименты проводятся в системе и какие методы
в каждом из них сравниваются. Метод, который система использует сейчас, выделен в таблице."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.core.services import AppContext
from src.core.settings import Settings, resolve_path
from src.recognition.face_models_info import FACE_MODEL_INFO
from src.reports.model import (
    Chart,
    ColumnFormat,
    Heading,
    Paragraph,
    Report,
    Table,
    format_cell,
)
from src.ui.views.common import METHODS_RU, STRATEGIES_RU, TRACKERS_RU, info_table

TAB_FACES = "вкладка «Распознавание лиц: сравнение»"
TAB_ALL = "вкладка «Все эксперименты»"
DATA_KIND_RU = {"real": "реальные записи", "demo": "демо-набор", "photos": "фото", "video": "видео"}


@dataclass(frozen=True)
class Experiment:
    num: str
    title: str
    question: str  # что выясняем
    methods: str  # что сравниваем — кратко
    data: str
    metrics: str
    script: str  # файл в benchmarks/
    result: str  # имя JSON-результата в outputs/benchmarks
    where: str  # где запускать в интерфейсе


EXPERIMENTS: list[Experiment] = [
    Experiment(
        "1",
        "Методы определения входа в зону",
        "какая опорная точка человека точнее определяет вход в опасную зону",
        "нижняя середина рамки, центр рамки, площадь пересечения, щиколотки",
        "размеченные видео: эталонные треки и пребывания в зонах",
        "точность и полнота событий, ложные события (у границы, короткие, дубли), задержка",
        "compare_zones.py",
        "compare_zones",
        TAB_ALL,
    ),
    Experiment(
        "2",
        "Трекинг людей",
        "какой трекер надёжнее сохраняет номер человека между кадрами",
        "ByteTrack, BoT-SORT",
        "размеченные видео с эталонными треками",
        "MOTA, IDF1, смены номера (ID Switches), прерывания, мс на кадр, FPS",
        "compare_trackers.py",
        "compare_trackers",
        TAB_ALL,
    ),
    Experiment(
        "3",
        "Модели распознавания лиц",
        "какая модель лучше узнаёт сотрудников и отсеивает посторонних",
        "SFace, AuraFace, Intel 0095, ArcFace R50, MobileFaceNet, dlib",
        "записи камер со списком «кто в кадре» (faces_videos.yaml)",
        "TAR при FAR 1 % (главный), EER, d′, Rank-1, FNIR/FPIR, мс на лицо",
        "compare_faces.py",
        "compare_faces",
        TAB_FACES,
    ),
    Experiment(
        "4",
        "Стратегии распознавания",
        "в какой момент распознавать лицо, чтобы статус допуска был верным и быстрым",
        "на каждом кадре, при входе в зону, по лучшему кадру трека",
        "размеченные видео с эталонным статусом допуска",
        "доля верных статусов, пропущенные нарушения, ложные тревоги, FPS, вызовы модели",
        "compare_strategies.py",
        "compare_strategies",
        TAB_ALL,
    ),
    Experiment(
        "5",
        "Порог времени в зоне",
        "сколько секунд пребывания считать входом, чтобы не было ложных событий",
        "порог 1 с, 3 с, 5 с",
        "те же треки, что в эксперименте 1",
        "ложные события от коротких заходов, полнота, задержка",
        "compare_zones.py --thresholds 1,3,5",
        "compare_zones",
        TAB_ALL,
    ),
    Experiment(
        "6",
        "Отказоустойчивость",
        "как система переносит обрыв сигнала и резкую смену освещения",
        "обрыв кадров, «чёрный экран», падение яркости, засветка",
        "одно видео с контролируемыми искажениями",
        "смены номера, MOTA, ложные входы и выходы, время восстановления",
        "test_robustness.py",
        "test_robustness",
        TAB_ALL,
    ),
    Experiment(
        "7",
        "Масштабирование",
        "как скорость и точность зависят от числа людей в кадре",
        "1, 3, 5 и 8 человек в кадре",
        "видео с разным числом людей (поле persons в манифесте)",
        "FPS, смены номера, MOTA, точность распознавания",
        "test_scalability.py",
        "test_scalability",
        TAB_ALL,
    ),
    Experiment(
        "8",
        "Детекторы людей",
        "какой детектор находит людей точнее, особенно дальних и мелких",
        "RTMDet-tiny, YOLO11n",
        "размеченные кадры с эталонными рамками людей",
        "AP50, лучший F1 и его порог, точность и полнота, полнота по росту в кадре, мс на кадр",
        "compare_detectors.py",
        "compare_detectors",
        TAB_ALL,
    ),
]


def last_run(bench_dir: Path | None, result: str) -> str:
    """«дата · тип данных · статус» последнего запуска по JSON-результату или «не запускался»."""
    if bench_dir is None:
        return "не запускался"
    path = bench_dir / f"{result}.json"
    if not path.is_file():
        return "не запускался"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "результат не читается"
    when = str(data.get("created_at") or "")
    try:
        when = datetime.fromisoformat(when).strftime("%d.%m.%Y %H:%M")
    except ValueError:
        when = when[:16] or "—"
    kind = DATA_KIND_RU.get(str(data.get("data_kind")), str(data.get("data_kind") or "—"))
    status = data.get("status")
    return " · ".join(x for x in (when, kind, str(status) if status else "") if x)


def overview_rows(bench_dir: Path | None) -> list[list[str]]:
    return [
        [
            e.num,
            e.title,
            e.question,
            e.methods,
            e.metrics,
            f"{e.where}; benchmarks/{e.script}",
            last_run(bench_dir, e.result),
        ]
        for e in EXPERIMENTS
    ]


@dataclass
class MethodTable:
    num: str
    title: str
    columns: list[str]
    rows: list[list[str]]
    current: set[int]  # строки, которые система использует сейчас


def _mark(is_current: bool) -> str:
    return "используется сейчас" if is_current else "сравнивается"


def method_tables(s: Settings) -> list[MethodTable]:
    """Методы каждого эксперимента; текущие методы системы берутся из настроек."""
    from src.ui.views.exp_zones import METHOD_ROWS

    key_by_name = {v: k for k, v in METHODS_RU.items()}
    zone_keys = [key_by_name[r[0]] for r in METHOD_ROWS]  # порядок строк описания методов
    zone_rows = [
        [r[0], r[1], r[2], r[3], _mark(key == s.zones.method)]
        for key, r in zip(zone_keys, METHOD_ROWS, strict=True)
    ]

    tracker_info = {
        "bytetrack": (
            "сопоставляет рамки соседних кадров по перекрытию (IoU) в три прохода; неуверенные "
            "детекции используются во втором проходе; движение предсказывает фильтр Калмана",
            "быстрый, устойчив к кратким пропускам детекции",
            "при движении камеры чаще теряет и меняет номер",
        ),
        "botsort": (
            "ByteTrack плюс компенсация движения камеры (особые точки, оптический поток, RANSAC) "
            "и уточнённый фильтр Калмана",
            "камера движется или дрожит, люди перекрывают друг друга",
            "медленнее из-за оценки движения камеры",
        ),
    }
    tracker_rows = [
        [TRACKERS_RU[k], *tracker_info[k], _mark(k == s.tracking.algorithm)] for k in TRACKERS_RU
    ]

    face_rows = []
    for key, m in FACE_MODEL_INFO.items():
        face_rows.append(
            [
                m.title,
                m.architecture,
                str(m.vector),
                m.license,
                "разрешена" if m.commercial else "только исследования",
                _mark(key == s.recognition.model),
            ]
        )

    strategy_info = {
        "every_frame": (
            "лицо ищется и распознаётся на каждом анализируемом кадре у каждого человека",
            "самый частый пересмотр решения",
            "самая дорогая: много вызовов модели, ниже FPS",
        ),
        "on_entry": (
            "попытка распознать в момент входа в зону и несколько повторов при неудаче",
            "дёшево, решение привязано к входу",
            "в момент входа лицо может быть повёрнуто или закрыто",
        ),
        "best_frame": (
            "на каждом кадре — только быстрый поиск лица и оценка качества; распознаётся лучший "
            "кадр трека, не чаще заданного числа раз",
            "лучшее качество лица при умеренных затратах",
            "решение может прийти чуть позже входа",
        ),
    }
    strategy_rows = [
        [STRATEGIES_RU[k], *strategy_info[k], _mark(k == s.recognition.strategy)]
        for k in STRATEGIES_RU
    ]

    dwell = s.zones.dwell_threshold_seconds
    threshold_rows = [
        [
            "1 с",
            "почти мгновенное подтверждение входа",
            "больше ложных событий от проходов у границы и коротких заходов",
            _mark(dwell == 1.0),
        ],
        [
            "3 с",
            "компромисс между задержкой и ложными событиями",
            "короткий заход до 3 с не подтверждается",
            _mark(dwell == 3.0),
        ],
        [
            "5 с",
            "меньше всего ложных событий",
            "самая большая задержка, короткие нарушения пропускаются",
            _mark(dwell == 5.0),
        ],
    ]

    robustness_rows = [
        ["Обрыв кадров", "кадры не поступают 30 с (обрыв потока камеры)", "время восстановления"],
        ["«Чёрный экран»", "30 с регистратор отдаёт чёрные кадры", "ложные выходы из зоны"],
        ["Падение яркости", "с заданного момента яркость падает до 35 %", "смены номера, MOTA"],
        ["Засветка", "вспышка на 3 с: кадр почти белый", "ложные входы и выходы"],
    ]

    scale_rows = [
        [str(n), what]
        for n, what in (
            (1, "базовая скорость и точность"),
            (3, "типичная рабочая смена у зоны"),
            (5, "плотная группа, начинаются перекрытия"),
            (8, "толпа: проверка скорости и смен номера"),
        )
    ]

    detector = Path(s.detection.model).name
    detector_rows = [
        [
            "RTMDet-tiny",
            "OpenMMLab, ONNX",
            "Apache-2.0",
            "лёгкий, коммерция разрешена, без ultralytics",
            _mark(detector.startswith("rtmdet")),
        ],
        [
            "YOLO11n",
            "Ultralytics, PyTorch (.pt)",
            "AGPL-3.0",
            "нужен пакет ultralytics; лицензия требует открыть код при распространении",
            _mark(detector.startswith("yolo")),
        ],
    ]

    return [
        MethodTable(
            "1",
            "Методы определения входа в зону",
            ["Метод", "Опорная точка", "Когда подходит", "Слабое место", "В системе"],
            zone_rows,
            {i for i, k in enumerate(zone_keys) if k == s.zones.method},
        ),
        MethodTable(
            "2",
            "Трекеры",
            ["Трекер", "Как работает", "Когда подходит", "Слабое место", "В системе"],
            tracker_rows,
            {i for i, k in enumerate(TRACKERS_RU) if k == s.tracking.algorithm},
        ),
        MethodTable(
            "3",
            "Модели распознавания лиц",
            ["Модель", "Архитектура", "Вектор", "Лицензия весов", "Коммерция", "В системе"],
            face_rows,
            {i for i, k in enumerate(FACE_MODEL_INFO) if k == s.recognition.model},
        ),
        MethodTable(
            "4",
            "Стратегии распознавания",
            ["Стратегия", "Как работает", "Сильная сторона", "Слабое место", "В системе"],
            strategy_rows,
            {i for i, k in enumerate(STRATEGIES_RU) if k == s.recognition.strategy},
        ),
        MethodTable(
            "5",
            "Пороги времени в зоне",
            ["Порог", "Что даёт", "Чем платим", "В системе"],
            threshold_rows,
            {i for i, v in enumerate((1.0, 3.0, 5.0)) if v == dwell},
        ),
        MethodTable(
            "6",
            "Искажения видео",
            ["Искажение", "Что моделирует", "На что смотрим"],
            robustness_rows,
            set(),
        ),
        MethodTable(
            "7",
            "Число людей в кадре",
            ["Людей", "Что проверяем"],
            scale_rows,
            set(),
        ),
        MethodTable(
            "8",
            "Детекторы людей",
            ["Детектор", "Происхождение", "Лицензия", "Особенности", "В системе"],
            detector_rows,
            {i for i, r in enumerate(detector_rows) if r[-1] == "используется сейчас"},
        ),
    ]


# ---------------------------------------------------------------- результаты экспериментов
@dataclass(frozen=True)
class Metric:
    key: str
    title: str
    fmt: ColumnFormat  # pct — доля (0–1), num — число, int — целое
    better: str  # «больше» / «меньше»


SCENARIO_RU = {
    "baseline": "Без искажений",
    "signal_loss_drop": "Обрыв кадров",
    "signal_loss_black": "«Чёрный экран»",
    "lighting_drop": "Падение яркости",
    "lighting_flash": "Засветка",
}


@dataclass(frozen=True)
class ResultSpec:
    num: str
    result: str  # имя JSON в outputs/benchmarks
    label_title: str  # заголовок колонки вариантов
    metrics: tuple[Metric, ...]

    def label(self, r: dict) -> str:
        if self.num == "1":
            return METHODS_RU.get(str(r.get("method")), str(r.get("method_ru")))
        if self.num == "2":
            return str(r.get("tracker_ru") or r.get("tracker"))
        if self.num == "3":
            from src.ui.views.exp_faces import short_title

            return short_title(str(r.get("model")))
        if self.num == "4":
            return STRATEGIES_RU.get(str(r.get("strategy")), str(r.get("strategy_ru")))
        if self.num == "5":
            return f"{float(r.get('threshold_s') or 0):g} с".replace(".", ",")
        if self.num == "6":
            return SCENARIO_RU.get(str(r.get("scenario")), str(r.get("scenario")))
        if self.num == "7":
            return f"{r.get('persons')} чел."
        return str(r.get("model"))

    def keep(self, r: dict, data: dict, s: Settings) -> bool:
        if self.num == "1":  # методы — при основном пороге
            main = data.get("main_threshold_s")
            return main is None or r.get("threshold_s") == main
        if self.num == "5":  # пороги — для метода, который использует система
            return r.get("method") == s.zones.method
        if self.num in ("3", "8"):  # недоступные модели (нет файла, нет пакета) — без цифр
            return str(r.get("status", "ok")) == "ok" or r.get("tar_far1") is not None
        return True


ZONE_METRICS = (
    Metric("precision", "Точность", "pct", "больше"),
    Metric("recall", "Полнота", "pct", "больше"),
    Metric("f1", "F1", "pct", "больше"),
    Metric("false_events", "Ложные события, шт.", "int", "меньше"),
    Metric("latency_s", "Задержка, с", "num", "меньше"),
)
RESULT_SPECS: list[ResultSpec] = [
    ResultSpec("1", "compare_zones", "Метод", ZONE_METRICS),
    ResultSpec(
        "2",
        "compare_trackers",
        "Трекер",
        (
            Metric("mota", "MOTA", "pct", "больше"),
            Metric("idsw", "Смены номера, шт.", "int", "меньше"),
            Metric("fragments", "Прерывания, шт.", "int", "меньше"),
            Metric("tracking_ms", "Трекинг, мс/кадр", "num", "меньше"),
            Metric("pipeline_fps", "FPS пайплайна", "num", "больше"),
        ),
    ),
    ResultSpec(
        "3",
        "compare_faces",
        "Модель",
        (
            Metric("tar_far1", "TAR при FAR 1 %", "pct", "больше"),
            Metric("rank1", "Rank-1", "pct", "больше"),
            Metric("auc", "AUC", "pct", "больше"),
            Metric("eer", "EER", "pct", "меньше"),
            Metric("d_prime", "d′", "num", "больше"),
            Metric("embed_ms", "мс на лицо", "num", "меньше"),
        ),
    ),
    ResultSpec(
        "4",
        "compare_strategies",
        "Стратегия",
        (
            Metric("correct_status_ratio", "Верный статус", "pct", "больше"),
            Metric("fps", "FPS", "num", "больше"),
            Metric("verdict_delay_s", "Время до решения, с", "num", "меньше"),
            Metric("embeddings", "Вызовов модели лица", "int", "меньше"),
        ),
    ),
    ResultSpec("5", "compare_zones", "Порог", ZONE_METRICS),
    ResultSpec(
        "6",
        "test_robustness",
        "Сценарий",
        (
            Metric("mota", "MOTA", "pct", "больше"),
            Metric("idsw", "Смены номера, шт.", "int", "меньше"),
            Metric("false_enter", "Ложные входы, шт.", "int", "меньше"),
            Metric("false_exit", "Ложные выходы, шт.", "int", "меньше"),
            Metric("recovery_s", "Восстановление, с", "num", "меньше"),
        ),
    ),
    ResultSpec(
        "7",
        "test_scalability",
        "Людей в кадре",
        (
            Metric("mota", "MOTA", "pct", "больше"),
            Metric("recognition_accuracy", "Точность распознавания", "pct", "больше"),
            Metric("fps", "FPS", "num", "больше"),
            Metric("idsw", "Смены номера, шт.", "int", "меньше"),
        ),
    ),
    ResultSpec(
        "8",
        "compare_detectors",
        "Детектор",
        (
            Metric("ap50", "AP50", "pct", "больше"),
            Metric("best_f1", "Лучший F1", "pct", "больше"),
            Metric("precision", "Точность", "pct", "больше"),
            Metric("recall", "Полнота", "pct", "больше"),
            Metric("detect_ms", "Детекция, мс/кадр", "num", "меньше"),
        ),
    ),
]


@dataclass
class ExperimentResult:
    num: str
    title: str
    spec: ResultSpec
    labels: list[str]
    values: dict[str, list[float | None]]  # ключ показателя → значения по вариантам
    meta: str  # дата, данные, статус
    warning: str
    metrics: list[Metric]  # показатели, для которых есть хотя бы одно значение

    def table(self) -> Table:
        cols = [self.spec.label_title] + [f"{m.title} ({m.better} — лучше)" for m in self.metrics]
        rows: list[list] = [
            [lb] + [self.values[m.key][i] for m in self.metrics] for i, lb in enumerate(self.labels)
        ]
        return Table(
            f"Эксперимент {self.num}. {self.title}",
            cols,
            rows,
            ["text"] + [m.fmt for m in self.metrics],
            note=f"Последний запуск: {self.meta}." + (f" {self.warning}" if self.warning else ""),
        )


def _number(v) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def experiment_results(s: Settings, bench_dir: Path | None) -> list[ExperimentResult]:
    """Результаты последних запусков по JSON в outputs/benchmarks — то, что есть на диске."""
    titles = {e.num: e.title for e in EXPERIMENTS}
    out: list[ExperimentResult] = []
    for spec in RESULT_SPECS:
        path = bench_dir / f"{spec.result}.json" if bench_dir else None
        if path is None or not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows = [r for r in data.get("summary") or [] if isinstance(r, dict)]
        rows = [r for r in rows if spec.keep(r, data, s)]
        if not rows:
            continue
        values = {m.key: [_number(r.get(m.key)) for r in rows] for m in spec.metrics}
        metrics = [m for m in spec.metrics if any(v is not None for v in values[m.key])]
        if not metrics:
            continue
        warning = ""
        if data.get("data_kind") == "demo":
            warning = (
                "Демо-набор: цифры проверяют только механизм оценки, выводы по ним не делаются."
            )
        elif data.get("warning"):
            warning = str(data["warning"])
        title = titles[spec.num]
        if spec.num == "5":
            title += f" (метод: {METHODS_RU.get(s.zones.method, s.zones.method)})"
        out.append(
            ExperimentResult(
                spec.num,
                title,
                spec,
                [spec.label(r) for r in rows],
                values,
                last_run(bench_dir, spec.result),
                warning,
                metrics,
            )
        )
    return out


def result_png(res: ExperimentResult) -> bytes | None:
    from src.reports.charts import metrics_png

    shares = [(m.title, res.values[m.key]) for m in res.metrics if m.fmt == "pct"]
    nums = [(m.title, res.values[m.key]) for m in res.metrics if m.fmt != "pct"]
    return metrics_png(res.labels, shares, nums)


def build_report(s: Settings, bench_dir: Path | None) -> Report:
    """Отчёт «Эксперименты»: план, методы, результаты и графики — для PDF, Word и Excel."""
    overview = Table(
        "Эксперименты",
        [
            "№",
            "Эксперимент",
            "Что выясняем",
            "Что сравниваем",
            "Главные показатели",
            "Где запустить",
            "Последний запуск",
        ],
        overview_rows(bench_dir),
    )
    methods = [
        Table(
            f"Эксперимент {t.num}. {t.title}",
            t.columns,
            t.rows,
            highlight=t.current,
            note="Зелёным — метод, который система использует сейчас." if t.current else "",
        )
        for t in method_tables(s)
    ]
    results = experiment_results(s, bench_dir)
    blocks: list = [
        Heading("1. План экспериментов"),
        Paragraph(
            "Все варианты внутри эксперимента обрабатывают одни и те же видео с одинаковыми "
            "параметрами, поэтому разница в показателях объясняется только методом. Метрики "
            "считаются по размеченным записям; демо-набор годится лишь для проверки механизма."
        ),
        overview,
        Heading("2. Методы, которые тестируются"),
        *methods,
        Heading("3. Результаты и графики"),
    ]
    if not results:
        blocks.append(Paragraph("Результатов пока нет: эксперименты ещё не запускались."))
    result_tables = []
    for res in results:
        t = res.table()
        result_tables.append(t)
        blocks.append(Heading(t.title, 2))
        blocks.append(Table("", t.columns, t.rows, t.formats, note=t.note))
        png = result_png(res)
        if png:
            blocks.append(Chart("", png, width_in=10.0))
    return Report(
        "Эксперименты: методы, результаты и графики",
        f"Система «Контроль опасных зон» · сформировано {datetime.now():%d.%m.%Y %H:%M}",
        blocks,
        sheets={"План": [overview], "Методы": methods, "Результаты": result_tables},
    )


def _signature(ctx: AppContext, bench_dir: Path | None) -> tuple:
    """Ключ кэша файлов: время изменения результатов и текущие методы системы."""
    stamps = []
    if bench_dir and bench_dir.exists():
        stamps = sorted((p.name, p.stat().st_mtime) for p in bench_dir.glob("*.json"))
    s = ctx.settings
    return (
        tuple(stamps),
        s.zones.method,
        s.zones.dwell_threshold_seconds,
        s.tracking.algorithm,
        s.recognition.model,
        s.recognition.strategy,
        s.detection.model,
    )


@st.cache_data(show_spinner=False, max_entries=4)
def _export_files(_ctx: AppContext, signature: tuple) -> dict[str, bytes]:
    from src.reports.docx import to_docx
    from src.reports.pdf import to_pdf
    from src.reports.xlsx import to_xlsx

    report = build_report(_ctx.settings, resolve_path(_ctx.settings.benchmark.output_dir))
    return {"pdf": to_pdf(report), "docx": to_docx(report), "xlsx": to_xlsx(report)}


def _render_downloads(ctx: AppContext, bench_dir: Path | None) -> None:
    st.markdown(
        "**Скачать** план, методы, результаты и графики одним документом. Файлы собираются из "
        "последних результатов экспериментов и текущих настроек."
    )
    with st.spinner("Подготовка файлов…"):
        files = _export_files(ctx, _signature(ctx, bench_dir))
    stamp = datetime.now().strftime("%Y%m%d")
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "PDF",
        files["pdf"],
        f"Эксперименты_{stamp}.pdf",
        "application/pdf",
        icon=":material/picture_as_pdf:",
        width="stretch",
        key="exp_plan_pdf",
    )
    c2.download_button(
        "Word",
        files["docx"],
        f"Эксперименты_{stamp}.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        icon=":material/description:",
        width="stretch",
        key="exp_plan_docx",
    )
    c3.download_button(
        "Excel",
        files["xlsx"],
        f"Эксперименты_{stamp}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        icon=":material/table_view:",
        width="stretch",
        key="exp_plan_xlsx",
    )


def _metric_chart(res: ExperimentResult, m: Metric):
    import altair as alt
    import pandas as pd

    from src.ui.views.exp_faces import TEXT

    d = pd.DataFrame({"Вариант": res.labels, "value": res.values[m.key]}).dropna()
    if d.empty:
        return None
    share = m.fmt == "pct"
    fmt_ = ".1%" if share else (".0f" if m.fmt == "int" else ".2f")
    dmax = float(d["value"].max()) * 1.22 or 1.0
    axis = alt.Axis(format=".0%") if share else alt.Axis()
    if share:
        step = 0.25 if dmax > 0.6 else 0.1 if dmax > 0.2 else 0.05
        axis = alt.Axis(
            format=".0%", values=[round(i * step, 4) for i in range(int(min(dmax, 1) / step) + 1)]
        )
    order = d.sort_values("value", ascending=m.better != "больше")["Вариант"].tolist()
    y = alt.Y("Вариант:N", sort=order, title=None)
    x = alt.X("value:Q", title=None, axis=axis, scale=alt.Scale(domainMax=dmax, nice=False))
    bars = (
        alt.Chart(d, title=f"{m.title} ({m.better} — лучше)")
        .mark_bar(color="#2F6DB5")
        .encode(y=y, x=x, tooltip=["Вариант", alt.Tooltip("value:Q", title=m.title, format=fmt_)])
    )
    text = (
        alt.Chart(d)
        .mark_text(align="left", dx=4, color=TEXT, fontSize=13)
        .encode(y=y, x=x, text=alt.Text("value:Q", format=fmt_))
    )
    return (bars + text).properties(height=34 * len(d) + 40)


def _render_results(ctx: AppContext, bench_dir: Path | None) -> None:
    from src.ui.views.exp_faces import _show

    results = experiment_results(ctx.settings, bench_dir)
    if not results:
        st.info(
            "Результатов пока нет. Запустите эксперименты на вкладке «Все эксперименты» или "
            "«Распознавание лиц: сравнение»."
        )
        return
    for res in results:
        with st.expander(
            f"Эксперимент {res.num}. {res.title} · {res.meta}", expanded=res.num in ("1", "3")
        ):
            if res.warning:
                st.warning(res.warning)
            t = res.table()
            info_table(
                t.columns,
                [[format_cell(v, t.fmt(c)) for c, v in enumerate(row)] for row in t.rows],
                numeric=set(range(1, len(t.columns))),
            )
            charts = [c for c in (_metric_chart(res, m) for m in res.metrics) if c is not None]
            for i in range(0, len(charts), 2):
                cols = st.columns(2)
                for col, chart in zip(cols, charts[i : i + 2], strict=False):
                    with col:
                        _show(chart)


def render(ctx: AppContext) -> None:
    st.markdown(
        "Какие эксперименты проводятся в системе и какие методы в них сравниваются. Все варианты "
        "внутри эксперимента обрабатывают **одни и те же** видео с одинаковыми параметрами, "
        "поэтому разница в показателях объясняется только методом. Метрики считаются по "
        "размеченным записям; демо-набор годится лишь для проверки механизма."
    )
    bench_dir = resolve_path(ctx.settings.benchmark.output_dir)
    with st.container(border=True):
        _render_downloads(ctx, bench_dir)
    st.subheader("Эксперименты")
    info_table(
        [
            "№",
            "Эксперимент",
            "Что выясняем",
            "Что сравниваем",
            "Главные показатели",
            "Где запустить",
            "Последний запуск",
        ],
        overview_rows(bench_dir),
    )
    st.subheader("Методы, которые тестируются")
    st.markdown(
        "Зелёным выделен метод, который система использует сейчас (по «Настройкам» и параметрам "
        "«Вход в зону»). Остальные — варианты для сравнения."
    )
    for t in method_tables(ctx.settings):
        with st.expander(
            f"Эксперимент {t.num}. {t.title}: вариантов — {len(t.rows)}",
            expanded=t.num in ("1", "3"),
        ):
            info_table(t.columns, t.rows, highlight=t.current)
    st.subheader("Результаты и графики")
    st.markdown(
        "Последние запуски каждого эксперимента: таблица показателей и графики по каждому "
        "показателю (у каждого графика подписано, что лучше — больше или меньше)."
    )
    _render_results(ctx, bench_dir)
