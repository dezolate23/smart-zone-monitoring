"""Пользователи интерфейса: учётные записи, роли, временные пароли, блокировки, журнал входов."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from src.admin.users import ROLES, AuthError, generate_password
from src.core.services import AppContext
from src.ui.views import rows
from src.ui.views.common import flash, page_header, show_flash

ACTION_RU = {
    "login": "Вход",
    "logout": "Выход",
    "session_timeout": "Выход по бездействию",
    "session_revoked": "Сеанс прерван (запись отключена)",
    "password_changed": "Смена пароля",
    "password_reset": "Выдан временный пароль",
    "user_created": "Создан пользователь",
    "user_updated": "Изменён пользователь",
    "user_deleted": "Удалён пользователь",
}
REASON_RU = {
    "bad_password": "неверный пароль",
    "unknown_login": "неизвестный логин",
    "locked": "учётная запись заблокирована",
    "disabled": "учётная запись отключена",
    "bad_current": "неверный текущий пароль",
}


def _fmt(dt) -> str:
    if dt is None:
        return "—"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone().strftime("%d.%m.%Y %H:%M")


def _show_temp_password(login: str, password: str) -> None:
    st.success(f"Временный пароль для «{login}» — передайте его пользователю лично:")
    st.code(password, language=None)
    st.caption(
        "Пароль показан один раз и нигде не хранится в открытом виде. При первом входе система "
        "попросит пользователя придумать свой пароль."
    )


COLUMNS = [1.1, 1.7, 1.1, 1.5, 1.2, 1.2, 0.95]
HEADERS = ["Логин", "ФИО", "Роль", "Состояние", "Временный пароль", "Последний вход", ""]
NEW_PASSWORD = "users_new_password"  # (логин, пароль) — показать один раз после перезапуска


def _locked(u) -> bool:
    lu = u.locked_until
    if lu is not None and lu.tzinfo is None:
        lu = lu.replace(tzinfo=timezone.utc)
    return bool(lu and lu > datetime.now(timezone.utc))


def _by() -> str | None:
    me = st.session_state.get("szm_user")
    return me.login if me else None


def _is_me(u) -> bool:
    me = st.session_state.get("szm_user")
    return me is not None and me.id == u.id


@st.dialog("Добавить пользователя", width="large")
def _add_dialog(ctx: AppContext) -> None:
    c1, c2, c3 = st.columns([1, 2, 1])
    login = c1.text_input("Логин", placeholder="ivanov", help="Латиница, цифры, . _ -")
    name = c2.text_input("ФИО")
    role = c3.selectbox("Роль", list(ROLES), index=1, format_func=ROLES.get)
    st.caption(
        "Система сама создаст временный пароль и покажет его один раз. Пользователь сменит "
        "его при первом входе."
    )
    if st.button("Сохранить", type="primary", icon=":material/save:"):
        temp = generate_password()
        try:
            ctx.users.create(login, temp, role, name, must_change_password=True, by=_by())
            st.session_state[NEW_PASSWORD] = (login.strip(), temp)
            st.rerun()
        except AuthError as exc:
            st.error(str(exc))


@st.dialog("Изменить пользователя", width="large")
def _edit_dialog(ctx: AppContext, user_id: int) -> None:
    u = ctx.users.get(user_id)
    if u is None:
        st.error("Пользователя уже нет.")
        return
    is_me = _is_me(u)
    st.markdown(f"**{u.login}** — логин не меняется.")
    name = st.text_input("ФИО", value=u.full_name or "")
    c1, c2 = st.columns(2)
    role = c1.radio("Роль", list(ROLES), index=list(ROLES).index(u.role), format_func=ROLES.get)
    active = c2.checkbox(
        "Вход разрешён",
        value=bool(u.active),
        disabled=is_me,
        help="Себя отключить нельзя — это делает другой администратор.",
    )
    if st.button("Сохранить", type="primary", icon=":material/save:"):
        try:
            ctx.users.update(user_id, role=role, active=active, full_name=name, by=_by())
            flash(f"Пользователь «{u.login}» сохранён")
            st.rerun()
        except AuthError as exc:
            st.error(str(exc))
    st.divider()
    st.markdown("**Пароль**")
    st.caption("Новый временный пароль; старый перестанет действовать.")
    c3, c4 = st.columns(2)
    if c3.button("Выдать временный пароль", icon=":material/key:"):
        try:
            temp = ctx.users.reset_password(user_id, by=_by())
            st.session_state[NEW_PASSWORD] = (u.login, temp)
            st.rerun()
        except AuthError as exc:
            st.error(str(exc))
    if _locked(u) and c4.button("Снять блокировку", icon=":material/lock_open:"):
        ctx.users.update(user_id, unlock=True, by=_by())
        flash(f"Блокировка с «{u.login}» снята")
        st.rerun()


@st.dialog("Удалить пользователя")
def _delete_dialog(ctx: AppContext, user_id: int) -> None:
    u = ctx.users.get(user_id)
    if u is None:
        st.error("Пользователя уже нет.")
        return
    st.markdown(f"**{u.login}** · {u.full_name or '—'} · {ROLES.get(u.role, u.role)}")
    if _is_me(u):
        st.warning("Себя удалить нельзя — это делает другой администратор.")
        return
    st.caption("Чтобы только временно закрыть вход, нажмите ✏️ и снимите «Вход разрешён».")
    sure = st.checkbox(f"Подтверждаю удаление пользователя «{u.login}»")
    if st.button("Удалить", type="primary", disabled=not sure, icon=":material/delete:"):
        try:
            ctx.users.delete(user_id, by=_by())
            flash(f"Пользователь «{u.login}» удалён")
            st.rerun()
        except AuthError as exc:
            st.error(str(exc))


def render(ctx: AppContext) -> None:
    page_header(
        "Пользователи",
        "Кто может входить в систему. <b>Администратор</b> видит все разделы и управляет "
        "пользователями. <b>Оператор</b> работает с главной панелью, анализом видео и журналом "
        "событий, но не меняет сотрудников, зоны, настройки и версии программы.",
    )
    if not ctx.settings.auth.enabled:
        st.warning(
            "Вход по паролю выключен (`auth.enabled: false` в `config/config.yaml`): интерфейс "
            "открыт всем. Учётные записи можно готовить заранее."
        )
    show_flash()
    if new := st.session_state.pop(NEW_PASSWORD, None):
        _show_temp_password(*new)
    if st.button("Добавить пользователя", type="primary", icon=":material/person_add:"):
        _add_dialog(ctx)

    users = ctx.users.list()
    if users:
        st.caption(
            "✏️ — ФИО, роль, разрешение входа, временный пароль и снятие блокировки; "
            "🗑 — удалить учётную запись."
        )
        with rows.table("users"):
            rows.header(COLUMNS, HEADERS)
            for u in users:
                r = rows.row(COLUMNS)
                r[0].markdown(f"**{u.login}**")
                r[1].markdown(u.full_name or "—")
                r[2].markdown(ROLES.get(u.role, u.role))
                r[3].markdown(
                    "⛔ отключён"
                    if not u.active
                    else "🔒 заблокирован"
                    if _locked(u)
                    else "✅ активен"
                )
                r[4].markdown("да, ждёт смены" if u.must_change_password else "—")
                r[5].markdown(_fmt(u.last_login))
                edit, delete = rows.actions(r[6], f"user_{u.id}", f"пользователя «{u.login}»")
                if edit:
                    _edit_dialog(ctx, u.id)
                if delete:
                    _delete_dialog(ctx, u.id)

    st.subheader("Журнал входов и изменений")
    log = ctx.users.read_log(200)
    if not log:
        st.info("Записей пока нет.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Время": datetime.fromisoformat(r["time"])
                    .astimezone()
                    .strftime("%d.%m.%Y %H:%M:%S"),
                    "Событие": ACTION_RU.get(r["action"], r["action"]),
                    "Логин": r["login"],
                    "Успех": "да" if r.get("ok", True) else "нет",
                    "Причина": REASON_RU.get(r.get("reason"), r.get("reason") or ""),
                    "Кто выполнил": r.get("by") or "",
                }
                for r in log
            ]
        ),
        hide_index=True,
        width="stretch",
        height=min(420, 40 + 35 * len(log)),
    )
