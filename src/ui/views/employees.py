from __future__ import annotations

import re
from datetime import date

import streamlit as st

from src.access.access_control import AccessControlManager
from src.access.permits import PERMIT_STATUS_RU, PermitIndex, permit_status
from src.core.services import AppContext
from src.core.types import AccessStatus, RecognitionResult, RecognitionStatus
from src.ui.views import rows
from src.ui.views.common import MODELS_RU, flash, page_header, show_flash
from src.ui.views.permits_page import permit_form, permit_rows, ru_date

# №, имя, должность, подразделение, согласие, шаблоны, допуски, зоны, действия
COLUMNS = [0.4, 1.7, 1.4, 1.3, 1.5, 1.0, 1.4, 0.9, 0.95]
HEADERS = [
    "№",
    "Имя",
    "Должность",
    "Подразделение",
    "Согласие на биометрию",
    "Шаблоны лица",
    "Допуски",
    "Зоны",
    "",
]
CARD_KEY = "emp_card"  # выбранный сотрудник в карточке под таблицей
SCAN_MIME = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}
REOPEN_KEY = "emp_reopen"  # после сохранения снова открыть окно сотрудника (для загрузки фото)

FACE_TIPS = """
**Загрузите 3–5 фотографий:**
- лицо анфас или почти анфас, оба глаза видны;
- лицо крупное (не меньше ~100 пикселей по высоте), резкое, ровно освещённое;
- без тёмных очков, маски, капюшона;
- хорошо, если снимки сделаны при разном освещении и с небольшими поворотами головы.
"""
FACE_HELP = (
    "3–5 фото JPG/PNG. Лицо анфас, оба глаза видны, крупно (от ~100 пикселей по высоте), "
    "резко, при ровном свете; без тёмных очков, маски и капюшона. Можно выбрать сразу "
    "несколько файлов или перетащить их сюда."
)
NO_CONSENT = (
    "Загрузка фото лица закрыта: у сотрудника не заполнены «Реквизиты согласия на обработку "
    "биометрии». Впишите номер и дату подписанного согласия, укажите «Дату согласия» и нажмите "
    "«Сохранить» — сразу после этого здесь появится загрузка фото."
)


def _employee_fields(departments: dict[int, str], emp=None, key: str = "emp_new"):
    """Поля сотрудника; возвращает (имя, должность, реквизиты согласия, дата согласия,
    подразделение)."""
    c1, c2, c0 = st.columns(3)
    name = c1.text_input(
        "ФИО / обозначение",
        value=emp.name if emp else "",
        placeholder="Сотрудник 1",
        key=f"{key}_n",
    )
    position = c2.text_input("Должность", value=emp.position if emp else "", key=f"{key}_p")
    options = [None, *departments]
    current = emp.department_id if emp and emp.department_id in departments else None
    department_id = c0.selectbox(
        "Подразделение",
        options,
        index=options.index(current),
        format_func=lambda d: "не указано" if d is None else departments[d],
        help="Из справочника «Подразделения». По подразделению фильтруется журнал событий.",
        key=f"{key}_dep",
    )
    c3, c4 = st.columns(2)
    consent_ref = c3.text_input(
        "Реквизиты согласия на обработку биометрии",
        value=(emp.consent_reference or "") if emp else "",
        placeholder="№ и дата документа (оставьте пустым, если согласия нет)",
        key=f"{key}_c",
    )
    consent_date = c4.date_input(
        "Дата согласия",
        value=(date.fromisoformat(emp.consent_date) if emp and emp.consent_date else date.today()),
        format="DD.MM.YYYY",
        key=f"{key}_d",
    )
    ref = consent_ref.strip()
    if ref and consent_date > date.today():
        st.warning("Дата согласия позже сегодняшней — проверьте дату в подписанном документе.")
    return (
        name,
        position,
        ref or None,
        consent_date.isoformat() if ref else None,
        department_id,
    )


def _departments(ctx: AppContext) -> dict[int, str]:
    return {d.id: d.name for d in ctx.org.list_departments()}


def _photo_caption(p: dict) -> str:
    models = ", ".join(
        MODELS_RU.get(m, m) + (f" ×{n}" if n > 1 else "") for m, n in p["models"].items()
    )
    when = p["created_at"]
    when_text = when.astimezone().strftime("%d.%m.%Y %H:%M") if when else "—"
    quality = f"{p['quality']:.2f}".replace(".", ",")
    parts = [p["source"]] if p["source"] else []
    return " · ".join([*parts, when_text, models, f"качество {quality}"])


def _delete_photo_popover(
    ctx: AppContext, emp_id: int, p: dict, key: str, in_dialog: bool, what: str
) -> None:
    with st.popover("Удалить", icon=":material/delete:"):
        st.markdown(f"Удалить {what}?")
        if st.button("Да, удалить", type="primary", key=f"{key}_rmph_{p['key']}"):
            n = ctx.delete_face_photo(emp_id, p["key"])
            st.session_state[f"{key}_msg"] = f"Удалено шаблонов лица: {n}"
            _rerun(in_dialog)


def _face_photos(ctx: AppContext, emp_id: int, key: str, in_dialog: bool) -> None:
    """Фото лица сотрудника, по которым построены шаблоны: миниатюра и «Удалить» у каждого.
    Шаблоны, построенные до появления миниатюр, — свёрнутым списком, тоже с удалением."""
    groups = ctx.employees.face_photos(emp_id)
    photos = [p for p in groups if not p["key"].startswith("tpl")]
    legacy = [p for p in groups if p["key"].startswith("tpl")]
    if photos:
        st.markdown(
            f"**Загруженные фото лица: {len(photos)}.** Если фото прикреплено по ошибке (чужое "
            "лицо, размытое, не тот сотрудник), удалите его — вместе с ним удаляются построенные "
            "по нему шаблоны всех моделей."
        )
    elif not legacy:
        st.markdown("Фото лица ещё не загружены.")
    per_row = 4
    for start in range(0, len(photos), per_row):
        cols = st.columns(per_row)
        for col, p in zip(cols, photos[start : start + per_row], strict=False):
            with col, st.container(border=True):
                if p["thumb"]:
                    st.image(p["thumb"], width=128)
                else:
                    st.markdown(":material/face: миниатюра не сохранилась")
                st.markdown(_photo_caption(p))
                _delete_photo_popover(
                    ctx, emp_id, p, key, in_dialog, "это фото и построенные по нему шаблоны лица"
                )
    if legacy:
        with st.expander(
            f"Шаблоны без миниатюры: {len(legacy)} (построены до того, как система стала "
            "запоминать миниатюры)",
            icon=":material/face:",
        ):
            st.markdown(
                "Для этих шаблонов фото не запоминалось, поэтому показать его нельзя. Если "
                "сомневаетесь в них, удалите все кнопкой ниже и загрузите фото заново."
            )
            for p in legacy:
                c1, c2 = st.columns([5, 1], vertical_alignment="center")
                c1.markdown(_photo_caption(p))
                with c2:
                    _delete_photo_popover(ctx, emp_id, p, key, in_dialog, "этот шаблон лица")


def _face_section(ctx: AppContext, emp, key: str, in_dialog: bool = False) -> None:
    """Загрузка фото лица с подсказкой, как их снять; без согласия — объяснение, что сделать.
    Ниже — уже загруженные фото с удалением ошибочных."""
    if msg := st.session_state.pop(f"{key}_msg", None):
        st.success(msg, icon=":material/check_circle:")
    for warn in st.session_state.pop(f"{key}_warn", []):
        st.warning(warn)
    counts = ctx.employees.template_counts().get(emp.id, {})
    if counts:
        st.markdown(
            "Уже есть шаблоны лица: "
            + ", ".join(f"{MODELS_RU.get(m, m)} — {n}" for m, n in counts.items())
        )
    if not emp.consent_reference:
        st.warning(NO_CONSENT, icon=":material/lock:")
        st.markdown(FACE_TIPS)
        if counts:
            _face_photos(ctx, emp.id, key, in_dialog)
        return
    left, right = st.columns([3, 2])
    with right, st.container(border=True):  # подсказка рядом с загрузкой — чёрным текстом
        st.markdown(":material/photo_camera: " + FACE_TIPS.strip())
    with left:
        ver = st.session_state.get(f"{key}_ver", 0)  # новый ключ — после сохранения поле пустое
        files = st.file_uploader(
            "Фотографии лица (3–5 шт.)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            help=FACE_HELP,
            key=f"{key}_files{ver}",
        )
        default_model = MODELS_RU.get(ctx.settings.recognition.model, "")
        # модель обычно не меняют — поле убрано в раскрывающийся блок с пояснением
        with st.expander(f"Модель распознавания: {default_model} (обычно менять не нужно)"):
            st.markdown(
                "Модель — нейросеть, которая превращает фото лица в числовой шаблон. Сравнивать "
                "можно только шаблоны одной модели, поэтому шаблон строится той моделью, которая "
                "распознаёт лица на видео (выбрана в «Настройках»). Другие модели отмечают только "
                "для сравнительных экспериментов."
            )
            models = st.multiselect(
                "Модели",
                list(MODELS_RU),
                default=[ctx.settings.recognition.model],
                format_func=MODELS_RU.get,
                key=f"{key}_models",
            )
        confirmed = st.checkbox(
            f"Подтверждаю наличие согласия: {emp.consent_reference}",
            help="Шаблон лица — биометрические персональные данные: их можно обрабатывать "
            "только с письменного согласия сотрудника. Отметкой вы подтверждаете, что проверили "
            "подписанный документ с этими реквизитами.",
            key=f"{key}_ok",
        )
        st.caption(
            "«Сохранить шаблоны лица» — система найдёт лицо на каждом фото, проверит качество и "
            "запомнит числовой шаблон; по нему сотрудник будет узнаваться на видео."
        )
        need = [
            text
            for text, ok in (
                ("загрузите фото", files),
                ("выберите модель", models),
                ("отметьте согласие", confirmed),
            )
            if not ok
        ]
        if need:
            st.caption("Чтобы построить шаблоны: " + ", ".join(need) + ".")
        if st.button(
            "Сохранить шаблоны лица",
            type="primary",
            disabled=bool(need),
            icon=":material/save:",
            key=f"{key}_build",
        ):
            with st.spinner("Вычисление шаблонов…"):
                try:
                    report = ctx.enroll_photos(
                        emp.id, [f.getvalue() for f in files], models, [f.name for f in files]
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                    report = None
            if report:
                st.session_state[f"{key}_msg"] = "Добавлено шаблонов: " + ", ".join(
                    f"{MODELS_RU.get(m, m)}: {n}" for m, n in report["added"].items()
                )
                st.session_state[f"{key}_warn"] = list(report["errors"])
                st.session_state[f"{key}_ver"] = ver + 1
                _rerun(in_dialog)
        st.caption(
            "Полные фотографии не хранятся: система сохраняет числовой шаблон лица и маленькую "
            "миниатюру лица (128×128), чтобы ошибочное фото можно было найти и удалить. "
            "Чтобы сотрудник получил статус «Допущен», выдайте ему допуск в зону "
            "(вкладки «Допуски» и «Списки допуска зон» в карточке под таблицей)."
        )
    if counts:
        _face_photos(ctx, emp.id, key, in_dialog)
        with st.popover("Удалить все фото и шаблоны сотрудника", icon=":material/delete_sweep:"):
            st.markdown("Удалить все фото лица и шаблоны этого сотрудника?")
            if st.button("Да, удалить всё", type="primary", key=f"{key}_del"):
                n = ctx.employees.delete_templates(emp.id)
                ctx.refresh_galleries()
                st.session_state[f"{key}_msg"] = f"Удалено шаблонов: {n}"
                _rerun(in_dialog)


def _rerun(in_dialog: bool) -> None:
    """В окне — перерисовать только окно (иначе оно закроется), на странице — всю страницу."""
    if in_dialog:
        st.rerun(scope="fragment")
    st.rerun()


def _scan_title(name: str) -> str:
    """Имя файла для показа и скачивания: без метки времени загрузки и «.enc»."""
    base = name[:-4] if name.endswith(".enc") else name
    return re.sub(r"^\d{8}-\d{6}_", "", base)


def _consent_scans(ctx: AppContext, emp_id: int, key: str, in_dialog: bool) -> None:
    """Скан подписанного согласия: загрузка, просмотр, скачивание, удаление."""
    st.caption(
        "Скан или фото подписанного согласия на обработку биометрии — PDF, JPG или PNG, до 20 МБ. "
        "Хранится в папке программы (при заданном ключе шифрования — зашифрованным) и удаляется "
        "вместе с сотрудником."
    )
    scans = ctx.employees.consent_scans(emp_id)
    for i, sc in enumerate(scans):
        title = _scan_title(sc["name"])
        data = ctx.employees.read_consent_scan(emp_id, sc["name"])
        c1, c2, c3 = st.columns([3, 1.2, 1])
        c1.markdown(
            f":material/description: **{title}** · загружен {sc['added']:%d.%m.%Y %H:%M} · "
            f"{max(1, sc['size'] // 1024)} КБ"
        )
        c2.download_button(
            "Скачать",
            data,
            file_name=title,
            mime=SCAN_MIME.get(sc["kind"], "application/octet-stream"),
            icon=":material/download:",
            key=f"{key}_dl{i}",
        )
        with c3.popover("Удалить", icon=":material/delete:"):
            st.markdown(f"Удалить скан «{title}»?")
            if st.button("Да, удалить скан", type="primary", key=f"{key}_rm{i}"):
                ctx.employees.delete_consent_scan(emp_id, sc["name"])
                _rerun(in_dialog)
        if sc["kind"] in (".jpg", ".jpeg", ".png"):
            with st.expander("Посмотреть скан", expanded=i == 0):
                st.image(data, width=520)
    if not scans:
        st.markdown("Скан согласия ещё не загружен.")
    n = st.session_state.get(f"{key}_n", 0)  # новый ключ поля — после сохранения поле пустое
    up = st.file_uploader(
        "Загрузить скан согласия",
        type=["pdf", "jpg", "jpeg", "png"],
        help="Отсканируйте или сфотографируйте подписанное согласие целиком, чтобы читались "
        "подпись и дата. Можно загрузить несколько файлов по очереди (например, страницы).",
        key=f"{key}_up{n}",
    )
    if up is not None and st.button(
        "Сохранить скан", type="primary", icon=":material/save:", key=f"{key}_save"
    ):
        try:
            ctx.employees.add_consent_scan(emp_id, up.name, up.getvalue())
        except ValueError as exc:
            st.error(str(exc))
        else:
            flash(f"Скан согласия «{up.name}» сохранён")
            st.session_state[f"{key}_n"] = n + 1
            _rerun(in_dialog)


PERMITS_HELP = (
    "Зона пускает сотрудника одним из двух способов. **Зона с видами допусков** (задаются в "
    "редакторе зон, например «Работы на высоте») — пускает, пока у сотрудника действуют все эти "
    "допуски; если у зоны есть ещё и список допуска, сотрудник должен быть и в нём. **Зона без "
    "видов допусков** — пускает только сотрудников из её списка допуска."
)


def zone_access(
    zones: list, permits: PermitIndex, employee_id: int, today: date | None = None
) -> list[tuple]:
    """Куда пустят сотрудника сейчас: [(зона, решение)] по действующим зонам — так же, как при
    обработке видео, если бы сотрудника узнали."""
    acm = AccessControlManager(permits, today)
    ident = RecognitionResult(0, RecognitionStatus.RECOGNIZED, employee_id)
    return [(z, acm.evaluate(ident, z)) for z in zones if z.active]


def _permits_section(ctx: AppContext, emp_id: int, key: str, in_dialog: bool) -> None:
    """Допуски сотрудника и доступ в зоны — всё в одном месте (окно ✏️ сотрудника)."""
    msg_key = f"{key}_msg"

    def saved(msg: str) -> None:
        st.session_state[msg_key] = msg
        _rerun(in_dialog)

    if msg := st.session_state.pop(msg_key, None):
        st.success(msg, icon=":material/check_circle:")
    with st.container(border=True):
        st.markdown(PERMITS_HELP)
    index = ctx.permits.index()
    zones = ctx.zones.list_zones()
    st.markdown("**Куда сотрудника пустят сейчас**")
    summary = zone_access(zones, index, emp_id)
    if not summary:
        st.markdown("Действующих зон нет.")
    for z, d in summary:
        mark = "✅" if d.status == AccessStatus.ALLOWED else "❌"
        rule = (
            "нужны допуски: " + ", ".join(index.name(t) for t in z.required_permit_ids)
            if z.required_permit_ids
            else "пускает по списку допуска"
        )
        st.markdown(f"{mark} **#{z.zone_id} «{z.name}»** — {d.detail} _({rule})_")

    st.markdown("**Допуски сотрудника** — удостоверения и наряды-допуски со сроками")
    own = [p for p in ctx.permits.list_permits() if p["employee_id"] == emp_id]
    today = date.today()
    if not own:
        st.markdown("Допусков нет.")
    for p in own:
        c1, c2 = st.columns([4, 1])
        c1.markdown(
            f"**{p['permit_type']}** · № {p['number'] or '—'} · с {ru_date(p['valid_from'])} "
            f"по {ru_date(p['valid_to'], 'бессрочно')} · "
            f"{PERMIT_STATUS_RU[permit_status(p['valid_from'], p['valid_to'], today)]}"
        )
        with c2.popover("Удалить", icon=":material/delete:"):
            st.markdown(f"Удалить допуск «{p['permit_type']}»?")
            if st.button("Да, удалить допуск", type="primary", key=f"{key}_rm{p['id']}"):
                ctx.permits.delete_permit(p["id"])
                saved(f"Допуск «{p['permit_type']}» удалён")
        with st.expander("Изменить или продлить", icon=":material/edit_calendar:"):
            permit_form(ctx, f"{key}_edit{p['id']}", permit=p, on_saved=saved)
    with st.expander("Выдать допуск", icon=":material/add:", expanded=not own):
        permit_form(ctx, f"{key}_add", employee_id=emp_id, on_saved=saved)

    st.markdown("**Списки допуска зон** — поимённо, в какие зоны можно входить")
    if not zones:
        st.markdown("Зоны ещё не созданы.")
        return
    current = [z.zone_id for z in zones if emp_id in z.allowed_employee_ids]
    chosen = st.multiselect(
        "Зоны, в списке допуска которых есть сотрудник",
        [z.zone_id for z in zones],
        default=current,
        format_func=lambda zid: f"#{zid} · {ctx.zones.get(zid).name}",
        key=f"{key}_zones",
    )
    if st.button("Сохранить списки допуска", icon=":material/save:", key=f"{key}_zones_save"):
        for z in zones:
            ids = set(z.allowed_employee_ids)
            ids.add(emp_id) if z.zone_id in chosen else ids.discard(emp_id)
            if ids != set(z.allowed_employee_ids):
                ctx.zones.set_allowed(z.zone_id, sorted(ids))
        saved("Списки допуска зон обновлены")


@st.dialog("Добавить сотрудника", width="large")
def _add_dialog(ctx: AppContext) -> None:
    name, position, ref, when, dep = _employee_fields(_departments(ctx))
    scan = st.file_uploader(
        "Скан подписанного согласия (необязательно)",
        type=["pdf", "jpg", "jpeg", "png"],
        help="PDF, JPG или PNG до 20 МБ. Можно загрузить и позже — кнопкой ✏️ в строке сотрудника.",
        key="emp_new_scan",
    )
    st.caption(
        "После добавления окно сотрудника откроется снова — там же загружаются фото лица "
        "(если заполнены реквизиты согласия)."
    )
    if st.button("Сохранить", type="primary", icon=":material/save:"):
        try:
            e = ctx.employees.create(name, position, ref, when, dep)
            if scan is not None:
                try:
                    ctx.employees.add_consent_scan(e.id, scan.name, scan.getvalue())
                except ValueError as exc:
                    st.error(f"Сотрудник добавлен, но скан не сохранён: {exc}")
                    st.stop()
            flash(f"Сотрудник №{e.id} «{e.name}» добавлен")
            st.session_state[CARD_KEY] = e.id
            if ref:  # согласие есть — сразу показать загрузку фото лица
                st.session_state[REOPEN_KEY] = e.id
            st.rerun()
        except ValueError as exc:
            st.error(f"Сотрудник не добавлен: {exc}")


@st.dialog("Изменить сотрудника", width="large")
def _edit_dialog(ctx: AppContext, emp_id: int) -> None:
    emp = ctx.employees.get(emp_id)
    if emp is None:
        st.error("Сотрудника уже нет в справочнике.")
        return
    st.markdown(f"**Сотрудник №{emp_id}**")
    name, position, ref, when, dep = _employee_fields(_departments(ctx), emp, f"emp_{emp_id}")
    if st.button("Сохранить", type="primary", icon=":material/save:"):
        try:
            ctx.employees.update(emp_id, name, position, ref, when, dep)
            flash(f"Сотрудник №{emp_id} сохранён")
            if ref and not emp.consent_reference:  # согласие внесено — открылась загрузка фото
                st.session_state[REOPEN_KEY] = emp_id
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    st.divider()
    st.markdown("#### :material/verified: Допуски и доступ в зоны")
    _permits_section(ctx, emp_id, f"dlg_permits_{emp_id}", in_dialog=True)
    st.divider()
    st.markdown("#### :material/description: Скан подписанного согласия")
    show_flash()
    _consent_scans(ctx, emp_id, f"dlg_scan_{emp_id}", in_dialog=True)
    st.divider()
    st.markdown("#### :material/face: Фото лица для распознавания")
    _face_section(ctx, emp, f"dlg_faces_{emp_id}", in_dialog=True)


@st.dialog("Удалить сотрудника")
def _delete_dialog(ctx: AppContext, emp_id: int) -> None:
    emp = ctx.employees.get(emp_id)
    if emp is None:
        st.error("Сотрудника уже нет в справочнике.")
        return
    st.markdown(f"**№{emp_id} · {emp.name}**")
    st.write(
        "Будут удалены карточка сотрудника, все биометрические шаблоны, сохранённые фото, "
        "сканы согласия, "
        "допуски и записи в списках допуска зон. События журнала сохраняются для аудита."
    )
    sure = st.checkbox("Подтверждаю удаление сотрудника и его биометрических данных")
    if st.button("Удалить сотрудника", type="primary", disabled=not sure, icon=":material/delete:"):
        ctx.delete_employee(emp_id)
        flash(f"Сотрудник «{emp.name}» удалён")
        st.rerun()


def _select_card(emp_id: int) -> None:
    st.session_state[CARD_KEY] = emp_id


def render(ctx: AppContext) -> None:
    page_header(
        "Сотрудники",
        "Справочник сотрудников: кого система должна узнавать и куда кому разрешён доступ. "
        "Сотрудник узнаётся <b>по лицу</b>. Фото лица загружаются только при письменном "
        "согласии сотрудника на обработку биометрии.",
    )
    show_flash()

    if st.button("Добавить сотрудника", type="primary", icon=":material/person_add:"):
        _add_dialog(ctx)

    employees = ctx.employees.list()
    if not employees:
        st.info("Сотрудников пока нет — добавьте первого кнопкой выше.")
        return
    counts = ctx.employees.template_counts()
    zones = ctx.zones.list_zones()
    permits = ctx.permits.list_permits()
    departments = _departments(ctx)
    today = date.today()

    def permits_cell(emp_id: int) -> str:
        own = [p for p in permits if p["employee_id"] == emp_id]
        if not own:
            return "—"
        sts = [permit_status(p["valid_from"], p["valid_to"], today) for p in own]
        bad = sts.count("expired") + sts.count("not_started")
        text = f"действуют: {len(own) - bad}"
        if sts.count("expiring"):
            text += f" (🟡 скоро истекает: {sts.count('expiring')})"
        if bad:
            text += f", 🔴 не действуют: {bad}"
        return text

    st.caption(
        "✏️ — изменить имя, должность, подразделение, **допуски и доступ в зоны**, согласие и "
        "**загрузить фото лица** (и открыть карточку ниже); 🗑 — удалить сотрудника."
    )
    reopen = st.session_state.pop(REOPEN_KEY, None)
    if reopen is not None and reopen in [e.id for e in employees]:
        _edit_dialog(ctx, reopen)
    with rows.table("employees"):
        rows.header(COLUMNS, HEADERS)
        for e in employees:
            r = rows.row(COLUMNS)
            r[0].markdown(f"**{e.id}**")
            r[1].markdown(e.name)
            r[2].markdown(e.position or "—")
            r[3].markdown(departments.get(e.department_id, "—"))
            consent = f"✅ {e.consent_reference}" if e.consent_reference else "❌ нет"
            if ctx.employees.consent_scans(e.id):
                consent += " · 📎 скан"
            r[4].markdown(consent)
            r[5].markdown(", ".join(f"{m}: {n}" for m, n in counts.get(e.id, {}).items()) or "—")
            r[6].markdown(permits_cell(e.id))
            r[7].markdown(
                ", ".join(f"#{z.zone_id}" for z in zones if e.id in z.allowed_employee_ids) or "—"
            )
            edit, delete = rows.actions(
                r[8],
                f"emp_{e.id}",
                f"сотрудника №{e.id}",
                on_edit=lambda eid=e.id: _select_card(eid),
            )
            if edit:
                _edit_dialog(ctx, e.id)
            if delete:
                _delete_dialog(ctx, e.id)

    st.subheader("Карточка сотрудника")
    emp_ids = [e.id for e in employees]
    if st.session_state.get(CARD_KEY) not in emp_ids:
        st.session_state.pop(CARD_KEY, None)
    emp_id = st.selectbox(
        "Сотрудник",
        emp_ids,
        format_func=lambda i: next(f"№{e.id} · {e.name}" for e in employees if e.id == i),
        key=CARD_KEY,
    )
    emp = ctx.employees.get(emp_id)
    st.caption("Имя, должность и согласие меняются кнопкой ✏️ в строке таблицы.")
    tab_c, tab1, tab_p, tab2 = st.tabs(
        [
            ":material/description: Согласие",
            ":material/face: Фото лица",
            ":material/verified: Допуски",
            ":material/lock_open: Списки допуска зон",
        ]
    )

    with tab_p:
        st.caption(
            "Удостоверения и наряды-допуски сотрудника со сроками действия. Зона, в которой заданы "
            "нужные виды допусков, пускает сотрудника, только пока его допуски действуют."
        )
        own = [p for p in permits if p["employee_id"] == emp_id]
        if own:
            permit_rows(ctx, own, f"emp{emp_id}_permits", with_employee=False)
        else:
            st.info("Допусков нет.")
        with st.expander("Выдать допуск", icon=":material/add:"):
            permit_form(ctx, f"emp_permit_add_{emp_id}", employee_id=emp_id)

    with tab_c:
        if emp.consent_reference:
            when = date.fromisoformat(emp.consent_date) if emp.consent_date else None
            st.markdown(
                f"Согласие на обработку биометрии: **{emp.consent_reference}**"
                + (f", дата согласия **{when:%d.%m.%Y}**" if when else "")
            )
        else:
            st.markdown("Реквизиты согласия не внесены — это делается кнопкой ✏️ в строке таблицы.")
        _consent_scans(ctx, emp_id, f"card_scan_{emp_id}", in_dialog=False)

    with tab1:
        # без согласия — кнопка ведёт в окно, где оно вносится и сразу загружаются фото
        if not emp.consent_reference and st.button(
            "Внести согласие и загрузить фото",
            icon=":material/edit:",
            key=f"faces_open_{emp_id}",
        ):
            _edit_dialog(ctx, emp_id)
        _face_section(ctx, emp, f"faces_{emp_id}")

    with tab2:
        st.caption(
            "Поимённый допуск. Для зон без требований к видам допусков в зону пускают только "
            "сотрудников из её списка."
        )
        if not zones:
            st.info("Зоны ещё не созданы.")
        else:
            current = [z.zone_id for z in zones if emp_id in z.allowed_employee_ids]
            chosen = st.multiselect(
                "Зоны, куда разрешён доступ",
                [z.zone_id for z in zones],
                default=current,
                format_func=lambda zid: f"#{zid} · {ctx.zones.get(zid).name}",
            )
            if st.button("Сохранить доступ", type="primary", icon=":material/save:"):
                for z in zones:
                    ids = set(z.allowed_employee_ids)
                    ids.add(emp_id) if z.zone_id in chosen else ids.discard(emp_id)
                    if ids != set(z.allowed_employee_ids):
                        ctx.zones.set_allowed(z.zone_id, sorted(ids))
                st.success("Списки допуска обновлены")
