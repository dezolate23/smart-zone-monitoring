"""Общие элементы интерфейса: подписи, оформление, ссылки между страницами."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from sqlalchemy import func, select

from src.core.services import AppContext
from src.storage.event_logger import total_counts
from src.storage.models import EventRecord, ProcessingRun

STATUS_RU = {
    "allowed": "Допущен",
    "denied": "Нет допуска",
    "unknown": "Неизвестный",
    "uncertain": "Неопределённо",
    None: "—",
}
# те же цвета, что у рамок на обработанном видео (src/visualization/video_visualizer.py)
STATUS_ICON = {"allowed": "🟢", "denied": "🔴", "unknown": "🟠", "uncertain": "🟡", None: "⚪"}


def status_label(status: str | None) -> str:
    return f"{STATUS_ICON.get(status, '⚪')} {STATUS_RU.get(status, status)}"


# ---------------------------------------------------------------- оформление
CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1500px;}
/* карточки показателей */
div[data-testid="stMetric"] {
  background: #F1F5FA; border: 1px solid #D3DCE8; border-radius: 0.8rem;
  padding: 0.9rem 1.1rem;
}
[data-testid="stMetricLabel"] p {font-size: 1rem; color: #000; font-weight: 600;}
/* без серых оттенков: подписи, пояснения, подсказки в полях — чёрным и не мельче основного текста */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
.stCaption, .stCaption * {color: #000 !important; font-size: 1rem !important; opacity: 1 !important;}
/* окна (st.dialog) выводятся вне .stApp — правила ниже действуют и в них */
:is(.stApp, [role="dialog"]) input::placeholder, :is(.stApp, [role="dialog"]) textarea::placeholder {color: #000 !important; opacity: 1 !important;}
:is(.stApp, [role="dialog"]) [data-baseweb="select"] [aria-selected], :is(.stApp, [role="dialog"]) [data-baseweb="select"] div {color: #000;}
:is(.stApp, [role="dialog"]) [data-testid="stTooltipIcon"] svg, :is(.stApp, [role="dialog"]) [data-testid="stTooltipHoverTarget"] svg {color: #000;}
:is(.stApp, [role="dialog"]) [data-testid="stExpander"] summary, :is(.stApp, [role="dialog"]) [data-testid="stExpander"] summary * {color: #000;}
:is(.stApp, [role="dialog"]) [data-testid="stMarkdownContainer"] small {color: #000; font-size: 0.95rem;}
:is(.stApp, [role="dialog"]) [data-testid="stWidgetLabel"] small, :is(.stApp, [role="dialog"]) [data-testid="stCheckbox"] label,
:is(.stApp, [role="dialog"]) [data-testid="stRadio"] label, :is(.stApp, [role="dialog"]) [data-testid="stToggle"] label {color: #000;}
:is(.stApp, [role="dialog"]) [data-testid="stSliderTickBar"], :is(.stApp, [role="dialog"]) [data-testid="stSliderTickBar"] *,
:is(.stApp, [role="dialog"]) [data-testid="stFileUploaderDropzoneInstructions"] *,
:is(.stApp, [role="dialog"]) [data-testid="stDateInputField"] * {color: #000 !important;}
/* недоступная кнопка: текст чёрный, отличается пунктирной рамкой и бледным фоном */
:is(.stApp, [role="dialog"]) button:disabled, :is(.stApp, [role="dialog"]) button:disabled * {color: #000 !important;}
:is(.stApp, [role="dialog"]) button:disabled {border-style: dashed !important; background: #EEF2F7 !important;}
/* подпись показателя переносится на вторую строку, а не обрезается многоточием */
[data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"],
[data-testid="stMetricLabel"] p {
  white-space: normal; overflow: visible; text-overflow: clip; word-break: normal; overflow-wrap: normal;
}
/* логотип в боковой панели — крупнее стандартного */
img[data-testid="stSidebarLogo"] {height: 3.4rem; max-width: 100%;}
[data-testid="stMetricValue"] {font-size: 2.1rem; color: #000;}
/* подзаголовок страницы */
.szm-subtitle {color: #000; font-size: 1.1rem; margin: -0.6rem 0 1.4rem 0; line-height: 1.5;}
/* номер шага */
.szm-step {display: flex; align-items: center; gap: 0.7rem; margin: 1.4rem 0 0.5rem 0;}
.szm-step .n {
  flex: none; width: 2rem; height: 2rem; border-radius: 50%; background: #1E5BB8; color: #fff;
  display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 1.05rem;
}
.szm-step .t {font-size: 1.3rem; font-weight: 650; color: #000;}
/* подписи полей ввода — того же размера, что основной текст */
[data-testid="stWidgetLabel"] p {font-size: 1rem; font-weight: 600; color: #000;}
/* кнопки и вкладки */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {font-weight: 600; padding: 0.45rem 1.1rem;}
button[data-baseweb="tab"] p {font-size: 1.05rem; font-weight: 600;}
/* боковая панель */
section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span {font-size: 1.1rem;}
/* боковая панель: пункты меню и заголовки групп — чисто белые, без приглушения */
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] *,
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] *,
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] * {color: #FFFFFF !important;}
section[data-testid="stSidebar"] .szm-side-note {color: #FFFFFF; font-size: 0.95rem; line-height: 1.45;}
section[data-testid="stSidebar"] .szm-side-user {
  color: #FFFFFF; font-size: 1rem; line-height: 1.45; margin: 0.3rem 0 0.6rem 0;
}
/* таблицы описаний (info_table): слова целиком, не помещается — прокрутка вбок */
.szm-info-wrap {overflow-x: auto; margin: 0.3rem 0 1rem 0; border: 1px solid #D3DCE8; border-radius: 0.6rem;}
.szm-info {border-collapse: collapse; width: 100%; color: #000; font-size: 0.98rem; background: #FFFFFF;}
.szm-info th {background: #E7EEF8; font-weight: 650; text-align: left; white-space: nowrap;}
.szm-info th, .szm-info td {
  padding: 0.45rem 0.65rem; border-bottom: 1px solid #D3DCE8; border-right: 1px solid #E3E9F1;
  vertical-align: top; word-break: normal; overflow-wrap: normal; hyphens: none; line-height: 1.4;
}
.szm-info tr:nth-child(even) td {background: #F7F9FC;}
.szm-info td.num {text-align: right; white-space: nowrap;}
.szm-info tr.best td {background: #E3F1E4; font-weight: 600;}
/* карточки итога сравнения: название модели переносится целыми словами */
.szm-card {border: 1px solid #D3DCE8; border-radius: 0.6rem; padding: 0.7rem 0.9rem; background: #FFFFFF;
  color: #000; height: 100%;}
.szm-card .l {font-size: 0.92rem; font-weight: 600;}
.szm-card .v {font-size: 1.35rem; font-weight: 700; line-height: 1.25; margin: 0.25rem 0 0.4rem 0;
  word-break: normal; overflow-wrap: normal;}
.szm-card .n {font-size: 0.95rem; line-height: 1.4;}
</style>
"""

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def inject_css() -> None:
    from src.ui.views.rows import TABLE_CSS

    st.markdown(CSS.replace("</style>", TABLE_CSS + "</style>"), unsafe_allow_html=True)


def page_header(title: str, subtitle: str | None = None) -> None:
    """Заголовок страницы и одна-две строки о том, для чего она."""
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="szm-subtitle">{subtitle}</div>', unsafe_allow_html=True)


_HYPHENATED = re.compile(r"[\w.]+(?:-[\w.]+)+")


def keep_hyphenated(html_text: str) -> str:
    """Слова через дефис («face-reidentification-retail-0095») не переносятся по дефису."""
    return _HYPHENATED.sub(
        lambda m: f'<span style="white-space:nowrap">{m.group(0)}</span>', html_text
    )


def info_table(
    columns: list[str],
    rows: list[list[Any]],
    numeric: set[int] | None = None,
    highlight: set[int] | None = None,
) -> None:
    """Таблица только для чтения: слова не разрываются, колонки — по самому длинному слову.

    ``numeric`` — номера колонок с числами (выравнивание вправо), ``highlight`` — номера строк,
    выделенных зелёным (например, лучшая модель). Текст ячеек экранируется."""
    from html import escape

    numeric = numeric or set()
    highlight = highlight or set()
    head = "".join(f"<th>{escape(str(c))}</th>" for c in columns)
    body = []
    for i, r in enumerate(rows):
        cells = "".join(
            f'<td class="num">{escape(str(v))}</td>'
            if j in numeric
            else f"<td>{keep_hyphenated(escape(str(v)))}</td>"
            for j, v in enumerate(r)
        )
        body.append(f'<tr class="best">{cells}</tr>' if i in highlight else f"<tr>{cells}</tr>")
    st.markdown(
        f'<div class="szm-info-wrap"><table class="szm-info"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def flash(message: str) -> None:
    """Сообщение об успехе, которое переживёт st.rerun() (показывается show_flash)."""
    st.session_state["_szm_flash"] = message


def show_flash() -> None:
    msg = st.session_state.pop("_szm_flash", None)
    if msg:
        st.success(msg, icon=":material/check_circle:")


def step(n: int, title: str) -> None:
    """Заголовок шага с номером в кружке — для страниц, где действия идут по порядку."""
    st.markdown(
        f'<div class="szm-step"><div class="n">{n}</div><div class="t">{title}</div></div>',
        unsafe_allow_html=True,
    )


def register_pages(pages: dict[str, object]) -> None:
    """Страницы, доступные пользователю этого сеанса (их регистрирует src/ui/app.py).

    Хранятся в состоянии сеанса, а не в модуле: у оператора и администратора разный набор.
    """
    st.session_state["_szm_pages"] = pages


def page_link(key: str, label: str, icon: str | None = None) -> None:
    """Ссылка на раздел; если раздел недоступен роли пользователя — ссылки нет."""
    page = st.session_state.get("_szm_pages", {}).get(key)
    if page is not None:
        st.page_link(page, label=label, icon=icon)


EVENT_RU = {
    "zone_intrusion": "Человек вошёл в зону",
    "zone_enter": "Вход в зону",
    "zone_exit": "Выход из зоны",
    "zone_dwell_confirmed": "Вход подтверждён",
    "access_review_required": "Требует проверки",
    "access_status_changed": "Статус уточнён",
}
TRACKERS_RU = {"bytetrack": "ByteTrack", "botsort": "BoT-SORT"}
METHODS_RU = {
    "center": "Центр bbox",
    "bottom_center": "Нижняя середина bbox",
    "area_overlap": "Площадь пересечения",
    "ankles": "Щиколотки (pose)",
}
MODELS_RU = {
    "sface": "SFace (OpenCV)",
    "auraface": "AuraFace v1 (fal.ai)",
    "intel0095": "Intel face-reidentification-retail-0095",
    "arcface": "ArcFace R50 (InsightFace)",
    "mobilefacenet": "ArcFace MobileFaceNet (InsightFace)",
    "dlib": "dlib / face_recognition",
}
STRATEGIES_RU = {
    "every_frame": "На каждом кадре",
    "on_entry": "При входе в зону",
    "best_frame": "По лучшему кадру трека",
}


def runs_frame(ctx: AppContext) -> pd.DataFrame:
    with ctx.db.session() as s:
        runs = list(s.scalars(select(ProcessingRun).order_by(ProcessingRun.started_at.desc())))
    rows = []
    for r in runs:
        st = r.stats or {}
        rows.append(
            {
                "run_id": r.run_id,
                "Источник": r.source,
                "Камера": r.camera_id,
                "Начало": r.started_at,
                "Кадров": st.get("frames_processed"),
                "Треков": st.get("unique_tracks"),
                "Событий": st.get("events"),
                "FPS": st.get("mean_fps"),
                "Видео": r.output_video,
                "Параметры": r.params,
            }
        )
    return pd.DataFrame(rows)


def event_counts(ctx: AppContext) -> dict[str, int]:
    summary = total_counts(ctx.db)  # то же правило, что на «Анализе видео»
    enters, viol = summary["entries"], summary["violations"]
    with ctx.db.session() as s:
        review = (
            s.scalar(select(func.count()).where(EventRecord.event_type == "access_review_required"))
            or 0
        )
        cams = {c for (c,) in s.execute(select(EventRecord.camera_id).distinct())}
    return {"enters": enters, "violations": viol, "review": review, "event_cameras": len(cams)}


REASON_RU = {
    "in_allow_list": "Есть в списке допуска зоны",
    "permits_valid": "Все нужные допуски действуют",
    "not_in_allow_list": "Нет в списке допуска зоны",
    "permit_missing": "Нет нужного допуска",
    "permit_expired": "Допуск истёк или ещё не действует",
    "not_in_gallery": "Лицо не похоже ни на одного сотрудника из справочника",
    # почему сотрудник не узнан
    "no_face": "Лицо не удалось разглядеть: не видно, слишком мелкое, размыто или повёрнуто",
    "no_face_observed": "Лицо в кадре не появилось (спиной к камере, закрыто или далеко)",
    "face_too_small": "Лицо слишком мелкое — человек далеко от камеры",
    "face_blurry": "Лицо размыто",
    "face_not_frontal": "Лицо повёрнуто от камеры",
    "low_detector_confidence": "Лицо видно плохо",
    "empty_gallery": "Нет ни одного шаблона лица — загрузите фото сотрудников",
    "not_attempted": "Распознавание ещё не выполнялось",
    "biometrics_disabled": "Распознавание по лицу выключено",
    "below_threshold_band": "Похож на сотрудника, но сходство недостаточное",
    "ambiguous_candidates": "Похож сразу на нескольких сотрудников",
    "conflicting_identities": "В разных кадрах похож на разных сотрудников",
}


def event_reason(r: dict) -> str:
    """Почему система приняла решение о допуске (по-русски) — для колонки «Причина».

    Если сотрудник не узнан, объясняет почему (лицо не видно, нет шаблонов и т. п.)."""
    d = r.get("details") or {}
    for key in ("access_reason", "recognition_reason"):
        text = REASON_RU.get(d.get(key) or "")
        if text:
            return d.get("access_detail") or text
    return d.get("access_detail") or ""


def camera_label(names: dict[int, str], camera_id) -> str:
    if camera_id is None or pd.isna(camera_id):
        return "—"
    cid = int(camera_id)
    return f"{cid} · {names[cid]}" if cid in names else f"Камера {cid}"


def local_datetime(value: Any) -> str | None:
    """Время из БД/журнала (UTC; ISO-строка с «Z» или datetime без пояса) → местное
    «ДД.ММ.ГГГГ ЧЧ:ММ:СС»."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return value
    if not isinstance(value, datetime):
        return str(value)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone().strftime("%d.%m.%Y %H:%M:%S")


def event_when(r: dict) -> str:
    """Когда было событие: время по часам камеры, если оно известно; иначе — время записи в
    журнал и позиция в видео (для видеофайла без времени начала съёмки)."""
    if r.get("timestamp"):
        return local_datetime(r["timestamp"]) or str(r["timestamp"])
    pos = float(r.get("video_position_s") or 0)
    video = f"видео +{int(pos // 60):02d}:{pos % 60:05.2f}"
    logged = local_datetime(r.get("created_at"))
    return f"{logged} · {video}" if logged else f"{video} (позиция видео)"


def events_to_frame(rows: list[dict], camera_names: dict[int, str] | None = None) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    names = camera_names or {}

    out = pd.DataFrame(
        {
            "Дата и время": [event_when(r) for r in rows],
            "Камера": df["camera_id"].map(lambda c: camera_label(names, c)),
            "Зона": df["zone_id"].astype(str) + " · " + df.get("zone_name", "").astype(str),
            "Track ID": df["track_id"],
            "Сотрудник": df["employee_name"].fillna("—"),
            "Тип события": df["event_type"].map(lambda x: EVENT_RU.get(x, x)),
            "Статус доступа": df["access_status"].map(status_label),
            "Причина": [event_reason(r) for r in rows],
            # текстом: пустое значение — «—», а не серое «None»
            "Уверенность": df["recognition_confidence"].map(
                lambda v: "—" if v is None or pd.isna(v) else f"{float(v):.2f}"
            ),
            "Кадр": df["frame_path"],
        }
    )
    return out
