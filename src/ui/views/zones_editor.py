"""Редактор зон: вершины ставятся кликами мыши по кадру, правятся в таблице."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.core.services import AppContext
from src.core.video_processor import VIDEO_EXTENSIONS, VideoSourceError, grab_preview_frame
from src.ui.components.zone_canvas import parse_value as zone_canvas_value
from src.ui.components.zone_canvas import zone_canvas
from src.ui.views import rows
from src.ui.views.common import flash, page_header, page_link, show_flash, step
from src.zones.zone_manager import Zone, ZoneValidationError
from src.zones.zone_motion import ZonePositioner

DISPLAY_W = 960
DRAFT = "zone_draft_points"
LAST_CLICK = "zone_last_click"


def _blank() -> np.ndarray:
    img = np.full((720, 1280, 3), 60, np.uint8)
    for x in range(0, 1280, 80):
        cv2.line(img, (x, 0), (x, 720), (80, 80, 80), 1)
    for y in range(0, 720, 80):
        cv2.line(img, (0, y), (1280, y), (80, 80, 80), 1)
    return img


@dataclass
class FrameChoice:
    image: np.ndarray
    second: float | None = None  # секунда видео, если кадр взят из видео
    video: Path | None = None


def _render(
    img: np.ndarray,
    zones: list[Zone],
    draft: list[tuple[float, float]],
    editing: int | None,
    shown: dict[int, list[tuple[float, float]]] | None = None,
) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for z in zones:
        if z.zone_id == editing:
            continue
        poly = (shown or {}).get(z.zone_id, z.polygon)
        pts = np.array([[x * w, y * h] for x, y in poly], np.int32)
        cv2.polylines(out, [pts], True, (40, 40, 230), 2)
        cv2.putText(
            out, f"#{z.zone_id}", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 230), 2
        )
    if draft:
        pts = np.array([[x * w, y * h] for x, y in draft], np.int32)
        if len(pts) >= 3:
            layer = out.copy()
            cv2.fillPoly(layer, [pts], (0, 200, 255))
            cv2.addWeighted(layer, 0.3, out, 0.7, 0, dst=out)
        cv2.polylines(out, [pts], len(pts) >= 3, (0, 200, 255), 2)
        for i, (px, py) in enumerate(pts):
            cv2.circle(out, (int(px), int(py)), 7, (0, 200, 255), -1)
            cv2.putText(
                out,
                str(i + 1),
                (int(px) + 8, int(py) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def camera_video_dir(ctx: AppContext, camera_id: int) -> Path:
    """Папка видео камеры в data/videos (сюда кладутся видео, загруженные в редакторе)."""
    return ctx.uploads_dir / f"camera_{camera_id}"


def save_camera_video(folder: Path, filename: str, data: bytes) -> Path:
    """Сохраняет загруженное видео в папку камеры; имя — без пути и пробелов."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(filename).name.replace(" ", "_")
    path.write_bytes(data)
    return path


def video_info(path: Path) -> tuple[float, float]:
    """Длительность (с) и частота кадров видео; запоминается на время сеанса."""
    cache = st.session_state.setdefault("zone_video_info", {})
    key = (str(path), path.stat().st_mtime if path.exists() else 0)
    if key not in cache:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        fps = fps if 1 <= fps <= 240 else 25.0
        cache[key] = (max(0.0, (n - 1) / fps) if n else 0.0, fps)
    return cache[key]


def _seek(key: str, delta: float | None, limit: float, to: float | None = None) -> None:
    """Перейти по видео: на ``delta`` секунд или на секунду ``to``."""
    cur = float(st.session_state.get(key, 0.0))
    new = to if to is not None else cur + (delta or 0.0)
    st.session_state[key] = round(min(limit, max(0.0, new)), 3)


def _video_frame(f: Path, key: str, marks: list[float]) -> FrameChoice | None:
    """Шкала времени видео, кнопки «кадр/секунда назад-вперёд», переход к кадрам разметки."""
    duration, fps = video_info(Path(f))
    step_s = round(1.0 / fps, 3)
    st.session_state[key] = round(min(float(st.session_state.get(key, 0.0)), duration), 3)
    sec = st.slider(
        f"Кадр видео (длительность {duration:.1f} с, {fps:g} кадр/с)",
        0.0,
        max(duration, step_s),
        step=step_s,
        format="%.2f с",
        key=key,
        help="Двигайте ползунок или нажимайте кнопки ниже. Зона показывается на каждом кадре "
        "сама: между кадрами разметки контур переносится плавно, а у движущейся камеры — "
        "вслед за изображением. Где контур лёг неточно — поправьте и сохраните на этом кадре.",
    )
    with st.container(horizontal=True, gap="small"):
        for label, delta in (("−5 с", -5.0), ("−1 с", -1.0), ("◀ кадр", -step_s)):
            st.button(label, key=f"{key}_{label}", on_click=_seek, args=(key, delta, duration))
        st.markdown(f"**{sec:.2f} с** · кадр {round(sec * fps) + 1}")
        for label, delta in (("кадр ▶", step_s), ("+1 с", 1.0), ("+5 с", 5.0)):
            st.button(label, key=f"{key}_{label}", on_click=_seek, args=(key, delta, duration))
    if marks:
        with st.container(horizontal=True, gap="small"):
            st.caption("Кадры разметки зоны:")
            for m in marks:
                st.button(
                    f"{m:g} с",
                    key=f"{key}_mark_{m}",
                    on_click=_seek,
                    args=(key, None, duration, m),
                    type="tertiary",
                    icon=":material/flag:",
                )
    try:
        frame = grab_preview_frame(f, sec)
        if frame is not None:
            return FrameChoice(frame, float(sec), Path(f))
        st.warning("На этой секунде кадра нет — видео короче. Сдвиньте ползунок левее.")
    except VideoSourceError as exc:
        st.error(str(exc))
    return None


def _rel_video(ctx: AppContext, path: Path | None) -> str | None:
    """Путь видео относительно data/videos (так он хранится в зоне как эталон)."""
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(ctx.uploads_dir.resolve()).as_posix()
    except ValueError:
        return None


def _frame_source(
    ctx: AppContext, camera_id: int, marks: list[float], reference: str | None
) -> FrameChoice:
    own = camera_video_dir(ctx, camera_id)
    files = sorted(
        (p for p in ctx.uploads_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda p: (own not in p.parents, str(p).lower()),  # сначала видео этой камеры
    )
    cam = ctx.cameras.get(camera_id)
    modes = ["Из видео", "Загрузить видео", "Загрузить изображение", "Пустой фон"]
    if cam is not None and cam.source:
        modes.insert(2, "С камеры (адрес потока)")
    mode = st.radio("Кадр для разметки", modes, horizontal=True)
    if mode == "Загрузить видео":
        up = st.file_uploader(
            "Видео с этой камеры (MP4, AVI, MKV, MOV)",
            type=["mp4", "avi", "mkv", "mov"],
            help=f"Файл сохранится в data/videos/{own.name} и будет доступен в «Из видео» и в "
            "«Анализе видео».",
        )
        if up is None:
            return FrameChoice(_blank())
        saved_key = f"zone_upload_{camera_id}_{up.name}_{up.size}"
        if saved_key not in st.session_state:
            if not st.button(
                "Сохранить видео",
                type="primary",
                icon=":material/save:",
                key=f"zone_upload_save_{camera_id}",
                help="Кадр для разметки появится после сохранения.",
            ):
                return FrameChoice(_blank())
            st.session_state[saved_key] = str(save_camera_video(own, up.name, up.getvalue()))
        path = Path(st.session_state[saved_key])
        st.caption(f"Сохранено: `{path.relative_to(ctx.uploads_dir).as_posix()}`")
        return _video_frame(path, f"zone_sec_up_{camera_id}", marks) or FrameChoice(_blank())
    if mode == "С камеры (адрес потока)":
        # кадр запрашивается по кнопке и запоминается: страница перерисовывается на каждый клик
        key = f"zone_cam_frame_{camera_id}"
        if st.button("Получить кадр с камеры", icon=":material/photo_camera:"):
            try:
                with st.spinner("Получение кадра с камеры…"):
                    st.session_state[key] = grab_preview_frame(cam.source, 0.0)
                if st.session_state[key] is None:
                    st.warning("Камера не вернула кадр — выберите другой источник.")
            except VideoSourceError as exc:
                st.session_state[key] = None
                st.error(f"Камера недоступна: {exc}")
        if st.session_state.get(key) is not None:
            return FrameChoice(st.session_state[key])
    elif mode == "Из видео" and files:
        rels = [p.relative_to(ctx.uploads_dir).as_posix() for p in files]
        f = st.selectbox(
            "Видео",
            files,
            index=rels.index(reference) if reference in rels else 0,
            format_func=lambda p: (
                p.relative_to(ctx.uploads_dir).as_posix()
                + (
                    " — эталон зоны"
                    if p.relative_to(ctx.uploads_dir).as_posix() == reference
                    else ""
                )
            ),
            help="Сначала — видео этой камеры (папка data/videos/camera_N), затем остальные. "
            "Эталон зоны — видео, на котором она размечена.",
            key=f"zone_video_{camera_id}",
        )
        same = _rel_video(ctx, f) == reference or reference is None
        choice = _video_frame(f, f"zone_sec_{camera_id}", marks if same else [])
        if choice is not None:
            return choice
    elif mode == "Из видео":
        st.info("Видео пока нет — выберите «Загрузить видео».")
    elif mode == "Загрузить изображение":
        up = st.file_uploader("Кадр камеры (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return FrameChoice(img)
    return FrameChoice(_blank())


def _contours_at(
    ctx: AppContext, camera_id: int, zones: list[Zone], choice: FrameChoice
) -> dict[int, list[tuple[float, float]]]:
    """Где будут зоны на выбранной секунде: с поправками и (если камера движется) с переносом
    вслед за изображением — так же, как при обработке. Вершины обрезаются до границ кадра."""
    if choice.second is None:
        return {z.zone_id: z.polygon for z in zones}
    follow = ctx.cameras.follows_motion(camera_id)
    video = choice.video
    positioner = ZonePositioner(
        ctx.settings.zones.motion,
        follow,
        (lambda sec: grab_preview_frame(video, sec)) if video is not None else None,
        source=video,
        reference_root=ctx.uploads_dir,
    )
    try:
        polys = positioner.update(choice.image, choice.second, zones)
    except Exception:  # noqa: BLE001 — показ контура не должен ломать редактор
        polys = {z.zone_id: z.polygon_at(choice.second) for z in zones}
    return {
        zid: [(min(1.0, max(0.0, x)), min(1.0, max(0.0, y))) for x, y in pts]
        for zid, pts in polys.items()
    }


def _rounded(pts) -> list[tuple[float, float]]:
    return [(round(float(x), 3), round(float(y), 3)) for x, y in pts]


def _rounded4(pts) -> list[tuple[float, float]]:
    return [(round(float(x), 4), round(float(y), 4)) for x, y in pts]


def _keyframes_block(ctx: AppContext, zone: Zone) -> None:
    """Поправки положения зоны на отдельных кадрах — свёрнутым списком, только если они есть."""
    if not zone.keyframes:
        return
    with st.expander(
        f"Поправки положения зоны на кадрах: {len(zone.keyframes)}", icon=":material/timeline:"
    ):
        st.caption(
            "Здесь положение зоны сохранено отдельно (кнопкой «Сохранить положение на N с»). "
            "Между такими кадрами зона переносится плавно. Ненужную поправку удалите."
        )
        for kf in zone.keyframes:
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                st.markdown(f"**{kf.time_s:g} с** · точек {len(kf.polygon)}")
                st.button(
                    "",
                    icon=":material/delete:",
                    key=f"kf_del_{zone.zone_id}_{kf.time_s}",
                    help=f"Удалить поправку на {kf.time_s:g} с",
                    on_click=_drop_keyframe,
                    args=(ctx, zone.zone_id, kf.time_s),
                )


def _drop_keyframe(ctx: AppContext, zone_id: int, second: float) -> None:
    zone = ctx.zones.get(zone_id)
    if zone is not None:
        ctx.zones.upsert(zone.without_keyframe(second))
        st.session_state["zone_selected"] = None  # контур перечитается с сохранённой зоны
        flash(f"Поправка на {second:g} с удалена")


ZONE_COLUMNS = [0.4, 2.0, 1.7, 0.8, 1.1, 1.6, 0.9, 0.9]
ZONE_HEADERS = [
    "№",
    "Зона",
    "Вид опасности",
    "Вход через",
    "Состояние",
    "Эталонное видео",
    "Кадров разметки",
    "",
]


CAMERA_KEY = "zone_cam"  # выбранная камера в редакторе (её ставит и окно «Изменить камеру»)


def zone_cells(z: Zone) -> list[str]:
    """Текст ячеек строки зоны (без колонки действий) — общий для редактора и окна камеры."""
    return [
        f"**{z.zone_id}**",
        z.name,
        z.hazard or "—",
        f"{z.dwell_threshold_seconds:g} с" if z.dwell_threshold_seconds else "—",
        "🟢 активна" if z.active else "⚪ выключена",
        f"`{Path(z.reference_video).name}`" if z.reference_video else "—",
        str(len(z.anchors())),
    ]


def open_in_editor(camera_id: int, zone_id: int | str = "__new__") -> None:
    """Подготовить редактор зон: камера и зона (или «Новая зона») будут выбраны при переходе."""
    st.session_state[CAMERA_KEY] = camera_id
    st.session_state[f"zone_sel_{camera_id}"] = zone_id


def _select_zone(sel_key: str, zone_id: int) -> None:
    st.session_state[sel_key] = zone_id


# ---------------------------------------------------------------- правка контура на кадре
def _clamp(v: float) -> float:
    return round(min(1.0, max(0.0, v)), 4)


def move_points(pts, dx: float, dy: float) -> list[tuple[float, float]]:
    """Сдвиг контура (доли кадра); вершины не выходят за кадр."""
    return [(_clamp(x + dx), _clamp(y + dy)) for x, y in pts]


def scale_points(pts, k: float) -> list[tuple[float, float]]:
    """Увеличение (k > 1) или уменьшение контура относительно его центра."""
    if not pts:
        return []
    cx = sum(x for x, _ in pts) / len(pts)
    cy = sum(y for _, y in pts) / len(pts)
    return [(_clamp(cx + (x - cx) * k), _clamp(cy + (y - cy) * k)) for x, y in pts]


def _move_draft(dx: float, dy: float) -> None:
    st.session_state[DRAFT] = move_points(st.session_state.get(DRAFT, []), dx, dy)


def _scale_draft(k: float) -> None:
    st.session_state[DRAFT] = scale_points(st.session_state.get(DRAFT, []), k)


def _quick_save(
    ctx: AppContext,
    action: str,
    camera_id: int,
    sel_key: str,
    name_key: str,
    zone_id: int | None,
    second: float | None,
    video: str | None,
) -> None:
    """Кнопки под кадром: создать зону, сохранить положение на кадре, удалить поправку.

    Вызывается до перерисовки страницы (on_click) — поэтому может выбрать новую зону в списке."""
    polygon = list(st.session_state.get(DRAFT, []))
    name = str(st.session_state.get(name_key, "")).strip()
    try:
        if action == "create":
            if not name:
                raise ValueError("впишите название зоны в шаге 1")
            zid = ctx.zones.next_id()
            z = Zone(
                zone_id=zid,
                name=name,
                camera_id=camera_id,
                polygon=polygon,
                reference_time_s=second or 0.0,
                reference_video=video if second is not None else None,
            )
            ctx.zones.upsert(z)
            st.session_state[sel_key] = zid
            msg = f"Зона #{zid} «{name}» создана. Переходите к следующим кадрам — она уже на них"
        else:
            zone = ctx.zones.get(zone_id)
            if zone is None:
                raise ValueError("зоны уже нет")
            if name:
                zone = zone.model_copy(update={"name": name})
            if action == "drop_keyframe":
                z = zone.without_keyframe(second)
                msg = f"Поправка на {second:g} с удалена"
            else:
                z = zone.with_contour(polygon, second, video, as_keyframe=action == "keyframe")
                msg = (
                    f"Положение зоны на {second:g} с сохранено"
                    if second is not None
                    else "Контур зоны сохранён"
                )
            ctx.zones.upsert(z)
        st.session_state["zone_selected"] = None  # контур перечитается с сохранённой зоны
        flash(msg)
    except (ZoneValidationError, ValueError) as exc:
        st.session_state["zone_quick_error"] = f"Не сохранено: {exc}"


@st.dialog("Удалить зону")
def _zone_delete_dialog(ctx: AppContext, zone_id: int) -> None:
    zone = ctx.zones.get(zone_id)
    if zone is None:
        st.error("Зоны уже нет.")
        return
    st.markdown(f"**#{zone.zone_id} · {zone.name}** — {ctx.cameras.label(zone.camera_id)}")
    st.caption("События журнала по этой зоне сохранятся.")
    sure = st.checkbox(f"Подтверждаю удаление зоны #{zone_id}")
    if st.button("Удалить зону", type="primary", disabled=not sure, icon=":material/delete:"):
        ctx.zones.delete(zone_id)
        st.session_state["zone_selected"] = None
        flash(f"Зона #{zone_id} удалена")
        st.rerun()


def _zones_table(ctx: AppContext, zones: list[Zone], sel_key: str, editing: int | None) -> None:
    """Зоны выбранной камеры: ✏️ открывает зону в редакторе ниже, 🗑 — удаление."""
    show_flash()
    if not zones:
        st.caption("На этой камере зон пока нет — нарисуйте первую ниже.")
        return
    with rows.table("zones"):
        rows.header(ZONE_COLUMNS, ZONE_HEADERS)
        for z in zones:
            r = rows.row(ZONE_COLUMNS)
            cells = zone_cells(z)
            if z.zone_id == editing:
                cells[1] += " ✏️ *редактируется*"
            for col, text in zip(r, cells, strict=False):
                col.markdown(text)
            _, delete = rows.actions(
                r[-1],
                f"zone_{z.zone_id}",
                f"зону #{z.zone_id}",
                on_edit=lambda zid=z.zone_id: _select_zone(sel_key, zid),
            )
            if delete:
                _zone_delete_dialog(ctx, z.zone_id)


def _zone_switcher(zones: list[Zone], sel_key: str, zone: Zone | None) -> None:
    """Кнопки над кадром: какая зона сейчас на холсте и «Редактировать» для красных зон."""
    others = [z for z in zones if zone is None or z.zone_id != zone.zone_id]
    if zone is None and not others:
        return
    lost = "Несохранённые изменения контура на кадре пропадут."
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        if zone is not None:
            st.markdown(f"Жёлтым — **#{zone.zone_id} · {zone.name}** (редактируется)")
            st.button(
                "Новая зона",
                icon=":material/add:",
                key="zone_switch_new",
                on_click=_select_zone,
                args=(sel_key, "__new__"),
                help="Нарисовать новую зону на этом кадре. " + lost,
            )
        else:
            st.markdown("Жёлтым — **новая зона**")
        for z in others:
            st.button(
                f"Редактировать #{z.zone_id} · {z.name}",
                icon=":material/edit:",
                key=f"zone_switch_{z.zone_id}",
                on_click=_select_zone,
                args=(sel_key, z.zone_id),
                help=f"Зона #{z.zone_id} показана красным: открыть её контур для правки на этом "
                "кадре (точки можно будет перетаскивать). " + lost,
            )


def _canvas_event(key: str) -> str | None:
    """id последнего действия на холсте (оно хранится в значении виджета)."""
    parsed = zone_canvas_value(st.session_state.get(key))
    return parsed[0] if parsed else None


def render(ctx: AppContext) -> None:
    page_header(
        "Редактор опасных зон",
        "Обведите опасный участок на кадре камеры кликами мыши и укажите, кому туда разрешён "
        "доступ. Изменения подхватываются даже во время обработки — перезапуск не нужен.",
    )
    ctx.zones.reload_if_changed()
    st.session_state.setdefault(DRAFT, [])

    step(1, "Камера и зона")
    c1, c2 = st.columns([2, 3])
    cams = ctx.cameras.list()
    if cams:
        cam_ids = [c.id for c in cams]
        if st.session_state.get(CAMERA_KEY) not in cam_ids:
            default = ctx.settings.video.camera_id
            st.session_state[CAMERA_KEY] = default if default in cam_ids else cam_ids[0]
        camera_id = c1.selectbox("Камера", cam_ids, format_func=ctx.cameras.label, key=CAMERA_KEY)
    else:
        camera_id = int(
            c1.number_input(
                "Камера (номер)", min_value=0, value=ctx.settings.video.camera_id, step=1
            )
        )
        page_link("cameras", "Добавить камеры в справочник", ":material/videocam:")
    zones = ctx.zones.list_zones(camera_id=camera_id)
    options = ["__new__", *[z.zone_id for z in zones]]
    sel_key = f"zone_sel_{camera_id}"
    if st.session_state.get(sel_key) not in options:  # зону удалили — выбор сбрасывается
        st.session_state.pop(sel_key, None)
    sel = c2.selectbox(
        "Зона",
        options,
        format_func=lambda o: (
            "➕ Новая зона" if o == "__new__" else f"#{o} · {ctx.zones.get(o).name}"
        ),
        key=sel_key,
        help="Новая зона или существующая — для правки. Править можно и кнопкой ✏️ в списке ниже.",
    )
    editing = None if sel == "__new__" else int(sel)
    zone = ctx.zones.get(editing) if editing else None
    name_key = f"zone_name_{camera_id}_{sel}"
    name = st.text_input(
        "Название зоны",
        value=zone.name if zone else "",
        placeholder="Например: Вода на полу, Штабель материалов",
        key=name_key,
        help="Для новой зоны впишите название, затем выберите видео и обведите зону на кадре.",
    )
    _zones_table(ctx, zones, sel_key, editing)

    step(2, "Видео или кадр с камеры")
    marks = [a for a, _ in zone.anchors()] if zone else []
    reference = zone.reference_video if zone else None
    choice = _frame_source(ctx, camera_id, marks, reference)
    frame = choice.image
    video_rel = _rel_video(ctx, choice.video)
    other_video = bool(zone and reference and video_rel and video_rel != reference)
    if zone is not None and reference:
        st.caption(
            f"Эталон зоны — видео `{reference}`: на нём размечено кадров — "
            f"{len(zone.anchors())}. На других видео этой камеры система находит зону по "
            "изображению, сравнивая кадр с кадрами эталона."
        )
    # контуры на выбранном кадре (с поправками, движением камеры, по эталону) — запоминаются,
    # чтобы не пересчитывать на каждый клик
    memo_key = (
        camera_id,
        str(choice.video),
        choice.second,
        tuple(z.model_dump_json() for z in zones),
        ctx.cameras.follows_motion(camera_id),
    )
    memo = st.session_state.get("zone_contours_memo")
    if memo is None or memo[0] != memo_key:
        memo = (memo_key, _contours_at(ctx, camera_id, zones, choice))
        st.session_state["zone_contours_memo"] = memo
    shown: dict[int, list[tuple[float, float]]] = memo[1]
    if st.session_state.get("zone_selected") != (sel, str(choice.video), choice.second):
        st.session_state["zone_selected"] = (sel, str(choice.video), choice.second)
        st.session_state[DRAFT] = list(shown.get(editing, [])) if editing else []
        # прежнее действие на холсте остаётся в значении виджета — оно не должно повториться
        st.session_state[LAST_CLICK] = _canvas_event(f"zone_canvas_{camera_id}")
    if other_video:
        st.info(
            "Это не эталонное видео зоны: контур показан там, где система найдёт зону по "
            "эталону. Если сохранить контур на этом видео, эталоном станет оно, а кадры "
            "разметки прежнего эталона будут удалены.",
            icon=":material/compare:",
        )
    elif choice.second is not None and ctx.cameras.follows_motion(camera_id) and zones:
        st.info(
            "Камера отмечена как движущаяся: зоны показаны там, где система расположит их на "
            "этом кадре, перенеся вслед за изображением. Если контур лёг неточно, поправьте его "
            "и сохраните положение на этом кадре.",
            icon=":material/videocam:",
        )

    step(3, "Контур зоны на кадре")
    st.caption(
        "Кликайте по краю опасного участка по порядку — каждая точка добавляется в конец "
        "(не меньше трёх). **Наведите на точку** — появятся стрелки: зажмите и перетащите её. "
        "Клик по линии контура добавляет точку на ней, перетаскивание внутри зоны сдвигает её "
        "целиком, правая кнопка по точке удаляет точку. Другие зоны этой камеры показаны красным."
    )
    _zone_switcher(zones, sel_key, zone)
    canvas_key = f"zone_canvas_{camera_id}"
    rgb = _render(frame, zones, [], editing, shown)  # контур рисует сам холст
    event = zone_canvas(rgb, st.session_state[DRAFT], key=canvas_key, max_width=DISPLAY_W)
    if event and event[0] != st.session_state.get(LAST_CLICK):
        st.session_state[LAST_CLICK] = event[0]
        st.session_state[DRAFT] = event[1]
        st.rerun()
    draft = st.session_state[DRAFT]

    d = 0.01  # шаг сдвига — 1 % кадра
    with st.container(horizontal=True, gap="small"):
        for label, icon, args in (
            ("", ":material/arrow_back:", (-d, 0.0)),
            ("", ":material/arrow_upward:", (0.0, -d)),
            ("", ":material/arrow_downward:", (0.0, d)),
            ("", ":material/arrow_forward:", (d, 0.0)),
        ):
            st.button(
                label,
                icon=icon,
                key=f"zone_mv_{args}",
                on_click=_move_draft,
                args=args,
                disabled=not draft,
                help="Сдвинуть контур на 1 % кадра",
            )
        st.button(
            "",
            icon=":material/zoom_in:",
            key="zone_scale_up",
            on_click=_scale_draft,
            args=(1.05,),
            disabled=len(draft) < 3,
            help="Увеличить контур на 5 %",
        )
        st.button(
            "",
            icon=":material/zoom_out:",
            key="zone_scale_down",
            on_click=_scale_draft,
            args=(1 / 1.05,),
            disabled=len(draft) < 3,
            help="Уменьшить контур на 5 %",
        )
        if st.button("Убрать последнюю точку", icon=":material/undo:", disabled=not draft):
            draft.pop()
            st.rerun()
        if st.button("Очистить контур", icon=":material/clear:", disabled=not draft):
            st.session_state[DRAFT] = []
            st.rerun()
        st.markdown(f"Точек в контуре: **{len(draft)}**")

    # быстрые действия на этом кадре
    if err := st.session_state.pop("zone_quick_error", None):
        st.error(err)
    args = (camera_id, sel_key, name_key, editing, choice.second, video_rel)
    with st.container(horizontal=True, gap="small"):
        if zone is None:
            st.button(
                "Сохранить новую зону",
                type="primary",
                icon=":material/save:",
                on_click=_quick_save,
                args=(ctx, "create", *args),
                disabled=len(draft) < 3 or not name.strip(),
                help="Нужны название (шаг 1) и не меньше трёх точек. Параметры доступа — в шаге 4.",
            )
        elif choice.second is None:
            st.button(
                "Сохранить контур",
                type="primary",
                icon=":material/save:",
                on_click=_quick_save,
                args=(ctx, "base", *args),
                disabled=len(draft) < 3,
            )
        elif other_video:
            st.button(
                "Сделать это видео эталоном и сохранить контур",
                type="primary",
                icon=":material/save:",
                on_click=_quick_save,
                args=(ctx, "base", *args),
                disabled=len(draft) < 3,
            )
        else:
            on_ref = abs(choice.second - zone.reference_time_s) < 1e-3
            st.button(
                f"Сохранить положение на {choice.second:g} с",
                type="primary",
                icon=":material/save:",
                on_click=_quick_save,
                args=(ctx, "base" if on_ref else "keyframe", *args),
                disabled=len(draft) < 3,
                help="Ключевой кадр, как в CVAT: между кадрами разметки зона переносится плавно.",
            )
            if zone.keyframe_at(choice.second) is not None:
                st.button(
                    f"Удалить поправку на {choice.second:g} с",
                    icon=":material/delete:",
                    on_click=_quick_save,
                    args=(ctx, "drop_keyframe", *args),
                )

    with st.expander("Точные координаты вершин (доли кадра 0…1) — можно править вручную"):
        edited = st.data_editor(
            pd.DataFrame(st.session_state[DRAFT], columns=["x", "y"]),
            num_rows="dynamic",
            # ключ зависит от точек: после перетаскивания на холсте таблица показывает новые
            key=f"vertices_{sel}_{abs(hash(tuple(map(tuple, st.session_state[DRAFT]))))}",
            width="stretch",
            column_config={
                c: st.column_config.NumberColumn(c, min_value=0.0, max_value=1.0, format="%.4f")
                for c in ("x", "y")
            },
        )
    polygon = [(float(r.x), float(r.y)) for r in edited.dropna().itertuples()]
    if _rounded4(polygon) != _rounded4(st.session_state[DRAFT]):  # правка в таблице → на холст
        st.session_state[DRAFT] = _rounded4(polygon)
        st.rerun()

    step(4, "Параметры доступа и сохранение")
    employees = ctx.employees.list()
    emp_names = {e.id: f"{e.id} · {e.name}" for e in employees}
    permit_names = ctx.permits.type_names()
    with st.form("zone_form"):
        c2, c3 = st.columns([1, 1])
        dwell = c2.selectbox(
            "Вход засчитывается через, с",
            [1.0, 3.0, 5.0, 10.0],
            index=(
                [1.0, 3.0, 5.0, 10.0].index(zone.dwell_threshold_seconds)
                if zone and zone.dwell_threshold_seconds in (1.0, 3.0, 5.0, 10.0)
                else 1
            ),
        )
        active = c3.checkbox("Активна", value=zone.active if zone else True)
        c4, c5 = st.columns(2)
        hazard = c4.text_input(
            "Вид опасности",
            value=zone.hazard if zone else "",
            placeholder="Электроустановка выше 1000 В",
        )
        responsible = c5.text_input(
            "Ответственный за зону",
            value=zone.responsible if zone else "",
            placeholder="Мастер участка Петров П. П.",
        )
        st.markdown("**Кого пускать в зону**")
        required = st.multiselect(
            "Нужные виды допусков",
            list(permit_names),
            format_func=permit_names.get,
            default=[p for p in (zone.required_permit_ids if zone else []) if p in permit_names],
            placeholder="не требуются",
            help="Если заданы — допускается сотрудник, у которого ВСЕ эти допуски действуют на "
            "сегодня. Истёкший допуск = «Нет допуска». Справочник — в разделе «Допуски».",
        )
        allowed = st.multiselect(
            "Список допуска (поимённо)",
            list(emp_names),
            format_func=emp_names.get,
            default=[e for e in (zone.allowed_employee_ids if zone else []) if e in emp_names],
            placeholder="никто" if not required else "все, у кого есть нужные допуски",
            help="Без видов допусков — допускаются только эти сотрудники. С видами допусков — "
            "необязательное ограничение: если список задан, нужны и допуски, и место в списке.",
        )
        st.caption(
            "Правило: виды допусков заданы → нужны действующие допуски (и место в списке, если он "
            "заполнен); не заданы → только сотрудники из списка."
        )
        contour_changed = zone is None or _rounded(polygon) != _rounded(shown.get(editing, []))
        save_as = "base"
        if zone is not None and choice.second is not None and not other_video:
            st.markdown("**Контур с этого кадра** (если его меняли)")
            on_reference = abs(choice.second - zone.reference_time_s) < 1e-3
            save_as = st.radio(
                "Как сохранить контур",
                ["keyframe", "base"],
                index=1 if on_reference else 0,
                horizontal=True,
                format_func={
                    "keyframe": f"Поправка на {choice.second:g} с (ключевой кадр)",
                    "base": f"Основной контур (опорный кадр — {choice.second:g} с)",
                }.get,
                help="Поправка уточняет положение зоны на этом кадре; между кадрами разметки зона "
                "переносится плавно. Основной контур заменяет исходный, а этот кадр становится "
                "опорным. Если контур не меняли, сохраняются только параметры зоны.",
            )
        saved = st.form_submit_button("💾 Сохранить зону", type="primary")
    if saved:
        try:
            params = {
                "name": name.strip() or (zone.name if zone else f"Зона {ctx.zones.next_id()}"),
                "camera_id": camera_id,
                "allowed_employee_ids": allowed,
                "required_permit_ids": required,
                "hazard": hazard.strip(),
                "responsible": responsible.strip(),
                "dwell_threshold_seconds": dwell,
                "active": active,
            }
            if zone is None:
                z = Zone(
                    zone_id=ctx.zones.next_id(),
                    polygon=polygon,
                    reference_time_s=choice.second or 0.0,
                    reference_video=video_rel if choice.second is not None else None,
                    **params,
                )
            else:
                base = zone
                if contour_changed:
                    base = zone.with_contour(
                        polygon, choice.second, video_rel, as_keyframe=save_as == "keyframe"
                    )
                z = Zone.model_validate({**base.model_dump(), **params})
            ctx.zones.upsert(z)
            st.session_state["zone_selected"] = None
            st.success(
                f"Зона #{z.zone_id} сохранена. Работающая обработка подхватит изменения без перезапуска."
            )
            if zone is not None:  # блок кадров разметки ниже — по сохранённой зоне
                zone = ctx.zones.get(z.zone_id)
        except (ZoneValidationError, ValueError) as exc:
            st.error(f"Зона не сохранена: {exc}")
    if zone is not None:
        _keyframes_block(ctx, zone)
