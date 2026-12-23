"""Пользователи интерфейса: вход по логину и паролю, роли «администратор» и «оператор».

* Пароль хранится только в виде хэша ``pbkdf2_sha256$итерации$соль$хэш`` (PBKDF2-HMAC-SHA256,
  600 000 итераций, соль 16 байт); сравнение — за постоянное время.
* После ``auth.max_failed_attempts`` неверных паролей подряд учётная запись блокируется на
  ``auth.lockout_minutes`` минут; администратор может снять блокировку раньше.
* Последнего активного администратора нельзя удалить, отключить или сделать оператором — иначе
  в систему некому будет войти для управления.
* Временный пароль (выданный администратором или командой сброса) требует смены при первом входе.
* Журнал входов и действий с учётными записями — ``data/admin/auth_log.jsonl`` (без паролей).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import string
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import func, select

from src.core.settings import AuthSettings, resolve_path
from src.storage.database import Database
from src.storage.models import User

ROLES = {"admin": "Администратор", "operator": "Оператор"}
ITERATIONS = 600_000
LOGIN_RE = re.compile(r"^[A-Za-z0-9._-]{3,64}$")
# какие страницы интерфейса доступны роли (ключи страниц — в src/ui/app.py)
OPERATOR_PAGES = frozenset({"dashboard", "analysis", "journal"})


class AuthError(ValueError):
    """Ошибка входа или управления пользователями (текст показывается пользователю)."""


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt, digest = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        calc = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt), int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(calc, bytes.fromhex(digest))


_DUMMY: list[str] = []


def _dummy_hash() -> str:
    """Хэш для холостой проверки несуществующего логина — по времени не отличить от настоящего."""
    if not _DUMMY:
        _DUMMY.append(hash_password(secrets.token_hex(8)))
    return _DUMMY[0]


def generate_password(length: int = 14) -> str:
    """Случайный пароль без похожих символов (0/O, 1/l/I) — его удобно переписать с листа."""
    alphabet = "".join(ch for ch in string.ascii_letters + string.digits if ch not in "0O1lI")
    while True:
        pw = "".join(secrets.choice(alphabet) for _ in range(length))
        if (
            any(c.isdigit() for c in pw)
            and any(c.isupper() for c in pw)
            and any(c.islower() for c in pw)
        ):
            return pw


def can_open(role: str, page_key: str) -> bool:
    return role == "admin" or page_key in OPERATOR_PAGES


@dataclass
class SessionUser:
    id: int
    login: str
    full_name: str
    role: str
    must_change_password: bool

    @property
    def role_ru(self) -> str:
        return ROLES.get(self.role, self.role)

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: datetime | None) -> datetime | None:
    if dt is not None and dt.tzinfo is None:  # SQLite возвращает время без зоны
        return dt.replace(tzinfo=timezone.utc)
    return dt


class UserRepository:
    def __init__(self, db: Database, settings: AuthSettings, log_path: Path | str | None = None):
        self.db = db
        self.settings = settings
        self.log_path = Path(log_path) if log_path else resolve_path("data/admin/auth_log.jsonl")

    # ---------- журнал
    def log(self, action: str, login: str, ok: bool = True, by: str | None = None, **extra) -> None:
        assert self.log_path is not None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "time": _now().isoformat(timespec="seconds"),
            "action": action,
            "login": login,
            "ok": ok,
            "by": by,
            **extra,
        }
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def read_log(self, limit: int = 200) -> list[dict]:
        if self.log_path is None or not self.log_path.is_file():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(x) for x in reversed(lines) if x.strip()]

    # ---------- чтение
    def count(self) -> int:
        with self.db.session() as s:
            return s.scalar(select(func.count()).select_from(User)) or 0

    def list(self) -> list[User]:
        with self.db.session() as s:
            return list(s.scalars(select(User).order_by(User.id)))

    def get(self, user_id: int) -> User | None:
        with self.db.session() as s:
            return s.get(User, user_id)

    def by_login(self, login: str) -> User | None:
        with self.db.session() as s:
            return s.scalar(select(User).where(func.lower(User.login) == login.strip().lower()))

    def _active_admins(self, s) -> int:
        return (
            s.scalar(
                select(func.count()).select_from(User).where(User.role == "admin", User.active == 1)
            )
            or 0
        )

    # ---------- проверки
    def check_password_rules(self, password: str, login: str = "") -> None:
        n = self.settings.min_password_length
        if len(password) < n:
            raise AuthError(f"Пароль должен быть не короче {n} символов")
        if not (any(c.isdigit() for c in password) and any(c.isalpha() for c in password)):
            raise AuthError("Пароль должен содержать и буквы, и цифры")
        if login and password.lower() == login.lower():
            raise AuthError("Пароль не должен совпадать с логином")

    # ---------- изменение
    def create(
        self,
        login: str,
        password: str,
        role: str = "operator",
        full_name: str = "",
        must_change_password: bool = True,
        by: str | None = None,
    ) -> User:
        login = login.strip()
        if not LOGIN_RE.match(login):
            raise AuthError(
                "Логин: 3–64 символа — латинские буквы, цифры, точка, дефис, подчёркивание"
            )
        if role not in ROLES:
            raise AuthError(f"Неизвестная роль: {role}")
        if self.by_login(login) is not None:
            raise AuthError(f"Логин «{login}» уже занят")
        self.check_password_rules(password, login)
        with self.db.session() as s:
            user = User(
                login=login,
                full_name=full_name.strip(),
                role=role,
                password_hash=hash_password(password),
                must_change_password=int(must_change_password),
            )
            s.add(user)
            s.commit()
        self.log("user_created", login, by=by, role=role)
        return user

    def authenticate(self, login: str, password: str) -> SessionUser:
        """Проверка логина и пароля. Сообщение об ошибке не раскрывает, что именно неверно."""
        generic = AuthError("Неверный логин или пароль")
        with self.db.session() as s:
            user = s.scalar(select(User).where(func.lower(User.login) == login.strip().lower()))
            if user is None:
                verify_password(password, _dummy_hash())  # то же время ответа, что и для логина
                self.log("login", login, ok=False, reason="unknown_login")
                raise generic
            locked = _aware(user.locked_until)
            if locked and locked > _now():
                minutes = max(1, int((locked - _now()).total_seconds() // 60) + 1)
                self.log("login", user.login, ok=False, reason="locked")
                raise AuthError(
                    f"Учётная запись временно заблокирована после неудачных попыток. "
                    f"Повторите через {minutes} мин. или обратитесь к администратору"
                )
            if not user.active:
                self.log("login", user.login, ok=False, reason="disabled")
                raise AuthError("Учётная запись отключена. Обратитесь к администратору")
            if not verify_password(password, user.password_hash):
                user.failed_attempts += 1
                if user.failed_attempts >= self.settings.max_failed_attempts:
                    user.locked_until = _now() + timedelta(minutes=self.settings.lockout_minutes)
                    user.failed_attempts = 0
                s.commit()
                self.log("login", user.login, ok=False, reason="bad_password")
                raise generic
            user.failed_attempts = 0
            user.locked_until = None
            user.last_login = _now()
            s.commit()
            self.log("login", user.login)
            return SessionUser(
                user.id, user.login, user.full_name, user.role, bool(user.must_change_password)
            )

    def change_password(self, user_id: int, current: str, new: str) -> None:
        """Смена собственного пароля (нужен текущий)."""
        with self.db.session() as s:
            user = s.get(User, user_id)
            if user is None:
                raise AuthError("Пользователь не найден")
            if not verify_password(current, user.password_hash):
                self.log("password_changed", user.login, ok=False, reason="bad_current")
                raise AuthError("Текущий пароль указан неверно")
            if verify_password(new, user.password_hash):
                raise AuthError("Новый пароль должен отличаться от текущего")
            self.check_password_rules(new, user.login)
            user.password_hash = hash_password(new)
            user.must_change_password = 0
            s.commit()
            self.log("password_changed", user.login, by=user.login)

    def reset_password(self, user_id: int, by: str | None = None, new: str | None = None) -> str:
        """Новый временный пароль (по умолчанию — случайный); при входе его потребуется сменить."""
        new = new or generate_password()
        with self.db.session() as s:
            user = s.get(User, user_id)
            if user is None:
                raise AuthError("Пользователь не найден")
            self.check_password_rules(new, user.login)
            user.password_hash = hash_password(new)
            user.must_change_password = 1
            user.failed_attempts = 0
            user.locked_until = None
            s.commit()
            self.log("password_reset", user.login, by=by)
        return new

    def update(
        self,
        user_id: int,
        *,
        role: str | None = None,
        active: bool | None = None,
        full_name: str | None = None,
        unlock: bool = False,
        by: str | None = None,
    ) -> None:
        with self.db.session() as s:
            user = s.get(User, user_id)
            if user is None:
                raise AuthError("Пользователь не найден")
            demote = (role is not None and role != "admin") or active is False
            if user.role == "admin" and user.active and demote and self._active_admins(s) <= 1:
                raise AuthError("Это последний администратор: его нельзя отключить или понизить")
            if role is not None:
                if role not in ROLES:
                    raise AuthError(f"Неизвестная роль: {role}")
                user.role = role
            if active is not None:
                user.active = int(active)
            if full_name is not None:
                user.full_name = full_name.strip()
            if unlock:
                user.locked_until = None
                user.failed_attempts = 0
            s.commit()
            self.log("user_updated", user.login, by=by, role=user.role, active=bool(user.active))

    def delete(self, user_id: int, by: str | None = None) -> None:
        with self.db.session() as s:
            user = s.get(User, user_id)
            if user is None:
                raise AuthError("Пользователь не найден")
            if user.role == "admin" and user.active and self._active_admins(s) <= 1:
                raise AuthError("Это последний администратор: его нельзя удалить")
            login = user.login
            s.delete(user)
            s.commit()
        self.log("user_deleted", login, by=by)

    def session_user(self, user_id: int) -> SessionUser | None:
        """Актуальные данные пользователя сеанса (роль могла измениться, запись — отключиться)."""
        user = self.get(user_id)
        if user is None or not user.active:
            return None
        return SessionUser(
            user.id, user.login, user.full_name, user.role, bool(user.must_change_password)
        )
