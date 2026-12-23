"""Анализ видео: по области на каждую камеру справочника, обработка идёт в фоне.

Плитка камеры — кадр (во время обработки — живой, с разметкой), кнопки «Запустить» /
«Остановить» и свёрнутые «Видео и настройки». Если человек находится в опасной зоне, в
плитке сразу появляется красная эмблема. Клик по кадру (или «Крупно») открывает камеру
крупно внизу страницы: большой кадр или обработанное видео, кто сейчас в зоне, журнал
камеры — все входы в опасные зоны за все запуски с фильтрами по дате, сотруднику и
подразделению."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from sqlalchemy import select

from src.core.services import AppContext, Job
from src.core.video_processor import VIDEO_EXTENSIONS, VideoSourceError, grab_preview_frame
from src.storage.event_logger import day_counts, entry_rows, query_events, summarize_entries
from src.storage.models import ProcessingRun
from src.ui.views.common import (
    METHODS_RU,
    MODELS_RU,
    STRATEGIES_RU,
    TRACKERS_RU,
    page_header,
    page_link,
    status_label,
)
from src.ui.views.event_card import events_table_with_card
from src.ui.views.event_filters import event_filters
from src.ui.views.zones_editor import camera_video_dir, save_camera_video
from src.visualization.video_visualizer import video_mime

FOCUS = "analysis_focus"  # камера, открытая крупно
SCROLL = "analysis_scroll"  # прокрутить к крупной области после выбора
COLS = 3  # плиток в ряду
REFRESH_S = 1.0  # как часто обновляются плитки во время обработки

ANALYSIS_CSS = """
<style>
[class*="st-key-camtile_"]:has(.szm-focused) { border: 2px solid #1e5bb8 !important; }
[class*="st-key-camtile_"]:has(.szm-alarm-now) {
  border: 2px solid #d32f2f !important; box-shadow: 0 0 0 4px rgba(211, 47, 47, .22);
}
.szm-alarm-now {
  background: #d32f2f; color: #fff; border-radius: 8px; padding: .45rem .7rem;
  font-weight: 700; line-height: 1.35; animation: szm-pulse 1s ease-in-out infinite;
}
.szm-alarm-now small { display: block; font-weight: 500; }
.szm-alarm-was {
  border: 2px solid #d32f2f; color: #b71c1c; border-radius: 8px; padding: .3rem .6rem;
  font-weight: 600; background: #fdecea;
}
.szm-alarm-big { font-size: 1.25rem; padding: .7rem 1rem; }
@keyframes szm-pulse { 0%, 100% { opacity: 1; } 50% { opacity: .72; } }
.szm-cam-status { color: #000; font-size: 1rem; }
.szm-cam-summary { color: #000; font-size: .95rem; margin-top: -.4rem; }
[class*="st-key-campreview_"] { position: relative; }
[class*="st-key-campreview_"] [class*="st-key-camopen_"] {
  position: absolute; inset: 0; z-index: 3; margin: 0 !important;
}
[class*="st-key-campreview_"] [class*="st-key-camopen_"] button {
  width: 100%; height: 100%; opacity: 0; cursor: zoom-in;
}
.szm-placeholder {
  aspect-ratio: 16 / 9; background: #e8edf3; border-radius: 6px; display: flex;
  align-items: center; justify-content: center; color: #000; text-align: center;
  padding: .5rem; font-size: .9rem;
}
</style>
"""

LIMITS = {
    0.0: "Всё видео",
    30.0: "Первые 30 секунд",
    60.0: "Первую минуту",
    300.0: "Первые 5 минут",
    600.0: "Первые 10 минут",
    1800.0: "Первые 30 минут",
    3600.0: "Первый час",
}

JOB_STATUS_RU = {
    "queued": "запускается",
    "running": "идёт обработка",
    "done": "готово",
    "cancelled": "остановлено",
    "failed": "ошибка",
}


# ---------------------------------------------------------------- источник и настройки
def _video_files(ctx: AppContext, camera_id: int) -> list[Path]:
    own = camera_video_dir(ctx, camera_id)
    return sorted(
        (p for p in ctx.uploads_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda p: (
            own not in p.parents,
            str(p).lower(),
        ),  # сначала видео этой камеры
    )


def _source(ctx: AppContext, cam) -> str | None:
    """Источник видео камеры: видео из data/videos, загрузка, поток камеры или RTSP-адрес."""
    cid = cam.id
    files = _video_files(ctx, cid)
    modes = ["file", "upload", "rtsp"]
    if cam.source:
        modes.insert(0, "stream")
    labels = {
        "stream": "Поток камеры",
        "file": "Видео из data/videos",
        "upload": "Загрузить видео",
        "rtsp": "RTSP-адрес",
    }
    mode = st.radio(
        "Источник",
        modes,
        format_func=labels.get,
        key=f"an{cid}_mode",
        index=0,
    )
    if mode == "stream":
        st.caption("Адрес потока — из справочника «Камеры». Задайте ограничение длительности.")
        return cam.source
    if mode == "file":
        if not files:
            st.info("В data/videos нет видео — выберите «Загрузить видео».")
            return None
        rels = [p.relative_to(ctx.uploads_dir).as_posix() for p in files]
        own = camera_video_dir(ctx, cid)
        has_own = any(own in p.parents for p in files)
        rel = st.selectbox(
            "Видео",
            rels,
            index=0 if has_own else None,  # чужое видео по умолчанию не подставляется
            placeholder="выберите видео",
            key=f"an{cid}_file",
            help="Сначала — видео этой камеры (data/videos/camera_N), затем остальные.",
        )
        return str(ctx.uploads_dir / rel) if rel else None
    if mode == "upload":
        up = st.file_uploader(
            "Видео с этой камеры (MP4, AVI, MKV, MOV)",
            type=["mp4", "avi", "mkv", "mov"],
            key=f"an{cid}_upload",
        )
        if up is None:
            return None
        saved = f"an{cid}_saved_{up.name}_{up.size}"
        if saved not in st.session_state:
            folder = camera_video_dir(ctx, cid)
            st.caption(
                f"Видео сохранится в data/videos/{folder.name} и появится в списке "
                "«Видео из data/videos»."
            )
            if not st.button(
                "Сохранить видео", type="primary", icon=":material/save:", key=f"an{cid}_save"
            ):
                return None
            st.session_state[saved] = str(save_camera_video(folder, up.name, up.getvalue()))
        st.success(f"Видео сохранено: {Path(st.session_state[saved]).name}")
        return st.session_state[saved]
    url = st.text_input(
        "RTSP-адрес",
        key=f"an{cid}_rtsp",
        placeholder="rtsp://camera.example.invalid/stream",
    )
    return url.strip() or None


def _params(ctx: AppContext, cam) -> dict[str, Any]:
    """Основные и дополнительные настройки обработки камеры."""
    s, cid = ctx.settings, cam.id
    c1 = c2 = st  # плитка узкая — поля друг под другом, во всю ширину
    model_opts = ["__off__", *MODELS_RU]
    model = c1.selectbox(
        "Распознавание лиц",
        model_opts,
        format_func=lambda m: "Выключено (без биометрии)" if m == "__off__" else MODELS_RU[m],
        index=model_opts.index(s.recognition.model) if s.recognition.enabled else 0,
        key=f"an{cid}_model",
    )
    max_s = c2.selectbox(
        "Сколько обработать",
        list(LIMITS),
        format_func=LIMITS.get,
        key=f"an{cid}_limit",
        help="Для потока камеры выберите ограничение, иначе обработка идёт до остановки.",
    )
    more = st.toggle("Дополнительные настройки", key=f"an{cid}_more")
    tracker, zone_method = s.tracking.algorithm, s.zones.method
    strategy, fps, motion = s.recognition.strategy, float(s.video.process_fps), "auto"
    if more:
        d1 = d2 = d3 = d4 = st
        tracker = d1.selectbox(
            "Трекер",
            list(TRACKERS_RU),
            format_func=TRACKERS_RU.get,
            index=list(TRACKERS_RU).index(tracker),
            key=f"an{cid}_tracker",
        )
        zone_method = d2.selectbox(
            "Метод проверки нахождения в зоне",
            list(METHODS_RU),
            format_func=METHODS_RU.get,
            index=list(METHODS_RU).index(zone_method),
            key=f"an{cid}_zmethod",
        )
        strategy = d3.selectbox(
            "Когда распознавать лицо",
            list(STRATEGIES_RU),
            format_func=STRATEGIES_RU.get,
            index=list(STRATEGIES_RU).index(strategy),
            disabled=model == "__off__",
            key=f"an{cid}_strategy",
        )
        fps = d4.number_input(
            "Частота анализа, кадр/с",
            min_value=1.0,
            max_value=30.0,
            value=fps,
            key=f"an{cid}_fps",
            help="Больше — точнее по времени, но медленнее.",
        )
        moving = ctx.cameras.follows_motion(cid)
        motion_labels = {
            "auto": f"Как в справочнике ({'камера движется' if moving else 'неподвижна'})",
            "on": "Включить — камера движется",
            "off": "Выключить — камера неподвижна",
        }
        motion = st.selectbox(
            "Зоны следуют за движением камеры",
            list(motion_labels),
            format_func=motion_labels.get,
            key=f"an{cid}_motion",
        )
    return {
        "tracker": tracker,
        "zone_method": zone_method,
        "recognition_enabled": model != "__off__",
        "recognition_model": None if model == "__off__" else model,
        "strategy": strategy,
        "process_fps": fps,
        "max_seconds": max_s or None,
        "motion_compensation": motion,
    }


def _summary(source: str | None, params: dict[str, Any]) -> str:
    """Коротко, что выбрано в свёрнутых настройках — видно без раскрытия."""
    if not source:
        what = "видео не выбрано"
    elif "://" in source:
        what = "поток камеры"
    else:
        what = Path(source).name
    faces = MODELS_RU.get(params.get("recognition_model") or "", "лица не распознаются")
    limit = LIMITS.get(float(params.get("max_seconds") or 0.0), "")
    return f"{what} · {faces.split(' (')[0]} · {limit.lower()}"


# ---------------------------------------------------------------- показ
def _preview_jpeg(source: str | None) -> bytes | None:
    """Первый кадр выбранного видео (для плитки до запуска); запоминается на сеанс."""
    if not source or "://" in source:
        return None
    path = Path(source)
    if not path.exists():
        return None
    cache = st.session_state.setdefault("analysis_previews", {})
    key = (str(path), path.stat().st_mtime)
    if key not in cache:
        import cv2

        try:
            frame = grab_preview_frame(path, 0.0)
        except VideoSourceError:
            frame = None
        if frame is None:
            cache[key] = None
        else:
            h, w = frame.shape[:2]
            if w > 640:
                frame = cv2.resize(frame, (640, int(h * 640 / w)))
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            cache[key] = buf.tobytes() if ok else None
    return cache[key]


def _who(item: dict[str, Any]) -> str:
    text = f"#{item['zone_id']} {html.escape(str(item['zone']))} · ID {item['track_id']}"
    if item.get("status"):
        text += f" · {html.escape(status_label(item['status']))}"
    if item.get("dwell") is not None:
        text += f" · {item['dwell']:.1f} с в зоне"
    return text


def _local_time(value: Any) -> str:
    """created_at из БД (UTC, в SQLite — без часового пояса) → местное «ЧЧ:ММ:СС»."""
    if not isinstance(value, datetime):
        return "—"
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone().strftime("%H:%M:%S")


def _today(ctx: AppContext, cid: int) -> dict[str, Any]:
    return day_counts(ctx.db, camera_id=cid)


def _today_text(day: dict[str, Any]) -> str:
    text = (
        f"Сегодня: входов в опасную зону {day['entries']}"
        f" · нарушений (без допуска) {day['violations']}"
    )
    if day["last_entry_at"] is not None:
        text += f" · последний вход в {_local_time(day['last_entry_at'])}"
    return text


def _alarm(ctx: AppContext, cid: int, job: Job | None, big: bool = False) -> None:
    """Красная эмблема — сразу при входе человека в опасную зону (и ещё несколько секунд после
    короткого входа). Ниже — сводка за сегодня из журнала: она сохраняется между запусками."""
    live = job.live if job is not None else None
    cls = " szm-alarm-big" if big else ""
    if live is not None and live.alarm:
        items = live.inside[:4]
        if not items and live.last_entry:  # уже вышел, но вход был только что
            last = live.last_entry
            items = [
                {
                    "zone_id": last.get("zone_id"),
                    "zone": last.get("zone_name") or "",
                    "track_id": last.get("track_id"),
                    "status": last.get("access_status"),
                }
            ]
        rows = "".join(f"<small>{_who(i)}</small>" for i in items)
        st.markdown(
            f'<div class="szm-alarm-now{cls}">⚠ ЧЕЛОВЕК В ОПАСНОЙ ЗОНЕ{rows}</div>',
            unsafe_allow_html=True,
        )
    day = _today(ctx, cid)
    if day["entries"] or day["violations"]:
        st.markdown(
            f'<div class="szm-alarm-was{cls}">⚠ {html.escape(_today_text(day))}</div>',
            unsafe_allow_html=True,
        )


def _status_line(job: Job | None) -> str:
    if job is None:
        return "не запускалась"
    text = JOB_STATUS_RU.get(job.status, job.status)
    live = job.live
    if job.active and live is not None:
        pct = f" · {live.progress:.0%}" if live.progress else ""
        fps = f" · {live.fps:.1f} кадр/с" if live.fps else ""
        return f"{text} · t={live.t:.1f} с{pct} · людей {live.people}{fps}"
    if job.status == "failed":
        return f"{text}: {job.error}"
    if job.result:
        st_ = job.result["stats"]
        return (
            f"{text} · событий {st_['events']} · входов в зону "
            f"{st_.get('zone_intrusion_events', 0)} · нарушений {st_.get('violations', 0)}"
        )
    return text


def _tile_live(ctx: AppContext, cid: int, source: str | None, was_active: bool) -> None:
    """Живая часть плитки: эмблема, кадр, состояние. Обновляется, пока идёт обработка."""
    job = ctx.camera_job(cid)
    if was_active and (job is None or not job.active):
        st.rerun()  # обработка закончилась — перерисовать страницу (кнопки, результат)
    if st.session_state.get(FOCUS) == cid:
        st.html('<span class="szm-focused"></span>')
    _alarm(ctx, cid, job)
    with st.container(key=f"campreview_{cid}"):
        img = job.live.frame_jpeg if job is not None and job.live is not None else None
        img = img or _preview_jpeg(source)
        if img:
            st.image(img, width="stretch")
        else:
            st.markdown(
                '<div class="szm-placeholder">'
                + ("Кадр появится после запуска" if source else "Выберите видео в настройках")
                + "</div>",
                unsafe_allow_html=True,
            )
        if st.button(
            "Открыть крупно",
            key=f"camopen_{cid}",
            help="Открыть камеру крупно внизу",
        ):
            _focus(cid)
            st.rerun()
    if job is not None and job.active and job.live is not None:
        st.progress(min(1.0, job.live.progress or 0.0))
    st.markdown(
        f'<div class="szm-cam-status">{html.escape(_status_line(job))}</div>',
        unsafe_allow_html=True,
    )


def _focus(cid: int) -> None:
    st.session_state[FOCUS] = cid
    st.session_state[SCROLL] = True


def _start(ctx: AppContext, cid: int, source: str | None, params: dict[str, Any]) -> str | None:
    if not source:
        return "не выбрано видео"
    try:
        ctx.start_camera_job(cid, source, params)
    except RuntimeError as exc:
        return str(exc)
    return None


def _tile(ctx: AppContext, cam, plans: dict[int, tuple[str | None, dict[str, Any]]]) -> None:
    cid = cam.id
    job = ctx.camera_job(cid)
    active = job is not None and job.active
    with st.container(border=True, key=f"camtile_{cid}"):
        head = st.container(horizontal=True, vertical_alignment="center", gap="small")
        live_box = st.container()
        actions = st.container(horizontal=True, gap="small")
        with st.expander("Видео и настройки", icon=":material/tune:"):
            source = _source(ctx, cam)
            params = _params(ctx, cam)
            zones = ctx.zones.list_zones(camera_id=cid, active_only=True)
            if zones:
                st.caption(
                    "Проверяются зоны: " + ", ".join(f"#{z.zone_id} «{z.name}»" for z in zones)
                )
            else:
                st.warning("У камеры нет активных зон — события создаваться не будут.")
                page_link("zones", "Нарисовать зону", ":material/pentagon:")
        st.markdown(
            f'<div class="szm-cam-summary">{html.escape(_summary(source, params))}</div>',
            unsafe_allow_html=True,
        )
        if cam.active:
            plans[cid] = (source, params)
        with head:
            if st.button(
                f"**{cam.id} · {cam.name}**",
                key=f"camtitle_{cid}",
                type="tertiary",
                icon=":material/videocam:",
                help="Открыть крупно внизу страницы",
            ):
                _focus(cid)
                st.rerun()
            if not cam.active:
                st.caption("выключена в справочнике")
        with live_box:
            st.fragment(_tile_live, run_every=REFRESH_S if active else None, key=f"tile_{cid}")(
                ctx, cid, source, active
            )
        with actions:
            if active:
                if st.button("Остановить", key=f"camstop_{cid}", icon=":material/stop:"):
                    ctx.stop_camera_job(cid)
                    st.rerun()
            elif st.button(
                "Запустить",
                key=f"camrun_{cid}",
                type="primary",
                icon=":material/play_arrow:",
                disabled=not cam.active or not source,
                help=(None if source else "Выберите видео в «Видео и настройки»"),
            ):
                err = _start(ctx, cid, source, params)
                if err:
                    st.session_state[f"an{cid}_err"] = err
                st.rerun()
            if st.button("Крупно", key=f"camzoom_{cid}", icon=":material/open_in_full:"):
                _focus(cid)
                st.rerun()
        if err := st.session_state.pop(f"an{cid}_err", None):
            st.error(f"Не запущено: {err}")


def _last_video(ctx: AppContext, cid: int) -> tuple[str, Any] | None:
    """Обработанное видео последнего запуска камеры (из истории — переживает перезапуск)."""
    with ctx.db.session() as s:
        runs = s.scalars(
            select(ProcessingRun)
            .where(ProcessingRun.camera_id == cid, ProcessingRun.output_video.is_not(None))
            .order_by(ProcessingRun.started_at.desc())
            .limit(5)
        )
        for run in runs:
            if run.output_video and Path(run.output_video).exists():
                return run.output_video, run.started_at
    return None


def _focus_live(ctx: AppContext, cid: int, was_active: bool) -> None:
    """Крупно: эмблема, большой кадр, кто сейчас в зоне, журнал событий камеры."""
    job = ctx.camera_job(cid)
    if was_active and (job is None or not job.active):
        st.rerun()
    _alarm(ctx, cid, job, big=True)
    live = job.live if job is not None else None
    day = _today(ctx, cid)
    left, right = st.columns([3, 1.3])
    with left:
        done_video = (
            job is not None
            and not job.active
            and job.result
            and job.result.get("output_video")
            and Path(job.result["output_video"]).exists()
        )
        if done_video:
            st.video(job.result["output_video"], format=video_mime(job.result["output_video"]))
        elif live is not None and live.frame_jpeg:
            st.image(live.frame_jpeg, width="stretch")
        elif last := _last_video(ctx, cid):
            st.video(last[0], format=video_mime(last[0]))
            st.caption(f"Обработанное видео последнего запуска ({_local_time(last[1])}).")
        else:
            st.info("Обработка камеры ещё не запускалась — нажмите «Запустить» в её области.")
    with right:
        st.markdown(f"**Состояние:** {html.escape(_status_line(job))}")
        st.markdown("**За сегодня (из журнала):**")
        m1, m2 = st.columns(2)
        m1.metric("Входов", day["entries"], help="Человек вошёл в опасную зону — сразу, без порога")
        m2.metric(
            "Нарушений",
            day["violations"],
            help=(
                "Вход в опасную зону без подтверждённого допуска (нет допуска, неизвестный, "
                "не распознан). Засчитывается сразу при входе."
            ),
        )
        if live is not None:
            st.markdown(
                f"**Этот запуск:** людей {live.people} · входов {live.entries} · "
                f"нарушений {live.violations} · событий {len(live.events)}"
            )
            st.markdown("**Сейчас в опасной зоне:**")
            if live.inside:
                for item in live.inside:
                    st.markdown(f"- 🔴 {_who(item)}")
            else:
                st.caption("никого")
    _camera_journal(ctx, cid)


CAMERA_JOURNAL_LIMIT = 20000  # записей камеры за выбранный период, читаемых из журнала


def _camera_journal(ctx: AppContext, cid: int) -> None:
    """Все входы людей в опасные зоны этой камеры из журнала (за все запуски) с фильтрами."""
    st.markdown("#### Журнал событий камеры")
    st.caption(
        "Все входы людей в опасные зоны этой камеры за все запуски — из журнала, новые вверху; "
        "во время обработки новые входы появляются сразу. Нажмите на строку — откроется кадр."
    )
    flt = event_filters(ctx, key=f"focus_flt_{cid}")
    rows = query_events(ctx.db, camera_id=cid, limit=CAMERA_JOURNAL_LIMIT, **flt.query())
    entries = flt.people(entry_rows(rows), context=rows)
    summary = summarize_entries(rows)
    shown = {id(r) for r in entries}
    violations = sum(1 for r in summary["violation_rows"] if id(r) in shown)
    st.markdown(
        f"Входов в опасные зоны: **{len(entries)}**, из них нарушений: **{violations}** "
        f"({flt.label})"
    )
    events_table_with_card(
        ctx,
        entries,
        key=f"focus_events_{cid}",
        empty="Входов в опасные зоны под выбранные условия нет.",
        height=min(420, 40 + 35 * max(len(entries), 1)),
        default_latest_violation=True,
    )
    page_link("journal", "Все события (выходы, проверки) — в журнале", ":material/fact_check:")


def _focus_area(ctx: AppContext, cid: int) -> None:
    cam = ctx.cameras.get(cid)
    if cam is None:
        st.session_state.pop(FOCUS, None)
        return
    job = ctx.camera_job(cid)
    active = job is not None and job.active
    st.divider()
    with st.container(key="camfocus"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(f"Камера {ctx.cameras.label(cid)} — крупно")
            if st.button("Свернуть", key="camfocus_close", icon=":material/close_fullscreen:"):
                st.session_state.pop(FOCUS, None)
                st.rerun()
        st.fragment(_focus_live, run_every=REFRESH_S if active else None, key="focus")(
            ctx, cid, active
        )
        if job is not None and not job.active and job.result:
            _result_details(job)
    if st.session_state.pop(SCROLL, False):
        st.html(
            "<script>setTimeout(() => (window.parent || window).document"
            ".querySelector('.st-key-camfocus')?.scrollIntoView({behavior: 'smooth'}), 300)"
            "</script>",
            unsafe_allow_javascript=True,
        )


def _result_details(job: Job) -> None:
    res = job.result or {}
    video = res.get("output_video")
    if video and Path(video).exists():
        st.download_button(
            "Скачать обработанное видео",
            Path(video).read_bytes(),
            file_name=f"processed_{res['run_id'][:8]}{Path(video).suffix}",
            mime=video_mime(video),
            icon=":material/download:",
            key=f"dl_{res['run_id']}",
        )
    with st.expander("Статистика и параметры запуска (JSON)"):
        st.code(
            json.dumps(res.get("stats", {}), ensure_ascii=False, indent=2, default=str),
            language="json",
        )


def render(ctx: AppContext) -> None:
    page_header(
        "Анализ видео",
        "Каждая камера справочника — отдельная область. Выберите видео в «Видео и настройки» "
        "и нажмите «Запустить»: обработка идёт в фоне, камеры можно запускать одновременно. "
        "Если человек в опасной зоне — в области камеры появится красная эмблема. Клик по кадру "
        "открывает камеру крупно внизу страницы вместе с журналом событий.",
    )
    st.markdown(ANALYSIS_CSS, unsafe_allow_html=True)
    toolbar = st.container(horizontal=True, vertical_alignment="center", gap="small")
    if not ctx.employees.template_counts():
        # без шаблонов лица узнавать не с кем — каждый вошедший будет «не распознан»
        st.warning(
            "Ни у одного сотрудника нет шаблонов лица — система видит вход в зону, но не может "
            "узнать, кто вошёл. Загрузите 3–5 фото лица сотрудника: «Сотрудники» → ✏️ → "
            "«Фото лица для распознавания» → «Построить шаблоны лица».",
            icon=":material/person_search:",
        )
        page_link("employees", "Сотрудники", ":material/badge:")
    cams = ctx.cameras.list()
    if not cams:
        st.info("В справочнике нет камер — добавьте их в разделе «Камеры».")
        page_link("cameras", "Камеры", ":material/videocam:")
        return
    plans: dict[int, tuple[str | None, dict[str, Any]]] = {}
    for i in range(0, len(cams), COLS):
        cols = st.columns(COLS)
        for col, cam in zip(cols, cams[i : i + COLS], strict=False):
            with col:
                _tile(ctx, cam, plans)

    running = [c.id for c in cams if (j := ctx.camera_job(c.id)) is not None and j.active]
    ready = [cid for cid, (src, _) in plans.items() if src and cid not in running]
    with toolbar:
        st.markdown("Сотрудник узнаётся **по лицу**.")
        page_link("settings", "Настройки распознавания", ":material/tune:")
        if st.button(
            f"Запустить все ({len(ready)})",
            icon=":material/play_circle:",
            disabled=not ready,
            key="cam_run_all",
            help="Запустить обработку всех включённых камер, у которых выбрано видео.",
        ):
            for cid in ready:
                src, params = plans[cid]
                if err := _start(ctx, cid, src, params):
                    st.session_state[f"an{cid}_err"] = err
            st.rerun()
        if st.button(
            f"Остановить все ({len(running)})",
            icon=":material/stop_circle:",
            disabled=not running,
            key="cam_stop_all",
        ):
            for cid in running:
                ctx.stop_camera_job(cid)
            st.rerun()
    if len(running) > 1:
        st.caption(
            f"Одновременно обрабатываются камеры: {len(running)}. Обработка идёт на процессоре, "
            "поэтому каждая камера обрабатывается медленнее, чем в одиночку."
        )
    focus = st.session_state.get(FOCUS)
    if focus is not None:
        _focus_area(ctx, int(focus))
