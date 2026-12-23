"""Вход в интерфейс: форма входа, первый администратор, смена пароля, выход, тайм-аут сеанса."""

from __future__ import annotations

import time

import streamlit as st

from src.admin.users import AuthError, SessionUser
from src.core.services import AppContext

USER_KEY = "auth_user_id"
SEEN_KEY = "auth_last_seen"
MSG_KEY = "auth_message"
OPEN_USER = SessionUser(0, "—", "Вход без пароля", "admin", False)  # auth.enabled: false


def logout(ctx: AppContext, reason: str = "logout") -> None:
    uid = st.session_state.pop(USER_KEY, None)
    st.session_state.pop(SEEN_KEY, None)
    st.session_state.pop("admin_ok", None)  # пароль раздела администрирования — тоже заново
    if uid:
        user = ctx.users.get(uid)
        if user is not None:
            ctx.users.log(reason, user.login)


def current_user(ctx: AppContext) -> SessionUser | None:
    """Пользователь сеанса или None, если нужно войти."""
    if not ctx.settings.auth.enabled:
        return OPEN_USER
    uid = st.session_state.get(USER_KEY)
    if uid is None:
        return None
    timeout = ctx.settings.auth.session_timeout_minutes * 60
    if time.time() - st.session_state.get(SEEN_KEY, 0) > timeout:
        logout(ctx, "session_timeout")
        st.session_state[MSG_KEY] = (
            f"Сеанс завершён: не было действий больше {ctx.settings.auth.session_timeout_minutes} "
            "мин. Войдите снова."
        )
        return None
    user = ctx.users.session_user(uid)
    if user is None:  # учётную запись удалили или отключили во время сеанса
        logout(ctx, "session_revoked")
        st.session_state[MSG_KEY] = "Учётная запись отключена. Обратитесь к администратору."
        return None
    st.session_state[SEEN_KEY] = time.time()
    return user


def _card_columns():
    return st.columns([1, 1.3, 1])[1]


def login_screen(ctx: AppContext) -> None:
    with _card_columns():
        st.markdown("<div style='height:3rem'></div>", unsafe_allow_html=True)
        st.title("Вход в систему")
        st.caption("Контроль опасных зон · введите логин и пароль, выданные администратором")
        if msg := st.session_state.pop(MSG_KEY, None):
            st.info(msg)
        if ctx.users.count() == 0:
            _first_admin(ctx)
            return
        with st.form("login_form"):
            login = st.text_input("Логин", autocomplete="username")
            password = st.text_input("Пароль", type="password", autocomplete="current-password")
            submitted = st.form_submit_button(
                "Войти", type="primary", icon=":material/login:", width="stretch"
            )
        if submitted:
            try:
                user = ctx.users.authenticate(login, password)
            except AuthError as exc:
                st.error(str(exc))
                return
            st.session_state[USER_KEY] = user.id
            st.session_state[SEEN_KEY] = time.time()
            st.rerun()
        st.caption(
            "Забыли пароль — обратитесь к администратору: он выдаст временный пароль. "
            "Пароль никому не сообщайте."
        )


def _first_admin(ctx: AppContext) -> None:
    st.warning(
        "В системе ещё нет ни одной учётной записи. Создайте учётную запись администратора — "
        "она нужна, чтобы входить в систему и выдавать доступ другим."
    )
    n = ctx.settings.auth.min_password_length
    with st.form("first_admin"):
        login = st.text_input("Логин администратора", value="")
        name = st.text_input("ФИО")
        pw = st.text_input(f"Пароль (не короче {n} символов, буквы и цифры)", type="password")
        pw2 = st.text_input("Повторите пароль", type="password")
        submitted = st.form_submit_button(
            "Сохранить и войти", type="primary", icon=":material/save:", width="stretch"
        )
    if submitted:
        if pw != pw2:
            st.error("Пароли не совпадают")
            return
        if ctx.users.count() > 0:  # кто-то успел создать администратора в другом окне
            st.rerun()
        try:
            ctx.users.create(login, pw, "admin", name, must_change_password=False, by="first_run")
            user = ctx.users.authenticate(login, pw)
        except AuthError as exc:
            st.error(str(exc))
            return
        st.session_state[USER_KEY] = user.id
        st.session_state[SEEN_KEY] = time.time()
        st.rerun()


def change_password_form(ctx: AppContext, user: SessionUser, key: str) -> bool:
    n = ctx.settings.auth.min_password_length
    with st.form(key, clear_on_submit=True):
        current = st.text_input("Текущий пароль", type="password")
        new = st.text_input(
            f"Новый пароль (не короче {n} символов, буквы и цифры)", type="password"
        )
        new2 = st.text_input("Повторите новый пароль", type="password")
        submitted = st.form_submit_button(
            "Сохранить новый пароль", type="primary", icon=":material/save:"
        )
    if not submitted:
        return False
    if new != new2:
        st.error("Новые пароли не совпадают")
        return False
    try:
        ctx.users.change_password(user.id, current, new)
    except AuthError as exc:
        st.error(str(exc))
        return False
    st.success("Пароль изменён")
    return True


def forced_change_screen(ctx: AppContext, user: SessionUser) -> None:
    with _card_columns():
        st.markdown("<div style='height:3rem'></div>", unsafe_allow_html=True)
        st.title("Смена пароля")
        st.info(
            f"{user.full_name or user.login}, вы вошли с временным паролем. Придумайте свой пароль — "
            "временный перестанет действовать."
        )
        if change_password_form(ctx, user, "forced_change"):
            st.rerun()
        if st.button("Выйти", icon=":material/logout:"):
            logout(ctx)
            st.rerun()


def sidebar_user_block(ctx: AppContext, user: SessionUser) -> None:
    if not ctx.settings.auth.enabled:
        return
    st.sidebar.markdown(
        f'<div class="szm-side-user">👤 <b>{user.full_name or user.login}</b><br>'
        f"{user.role_ru} · логин {user.login}</div>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.sidebar.columns(2)
    with c1.popover("Пароль", icon=":material/key:", width="stretch"):
        change_password_form(ctx, user, "sidebar_change")
    if c2.button("Выйти", icon=":material/logout:", width="stretch"):
        logout(ctx)
        st.rerun()
