"""Пароль раздела «Администрирование» (необязательный).

Режимы (по убыванию приоритета):
    env    — задана переменная окружения ``SZM_ADMIN_PASSWORD`` (обычно в ``.env``);
    stored — пароль задан в самой панели; хранится только хэш в ``data/admin/admin_auth.json``;
    open   — пароля нет, панель открыта всем, у кого есть доступ к интерфейсу.

Хэш — PBKDF2-HMAC-SHA256 (600 000 итераций, соль 16 байт), сравнение за постоянное время.
Файл лежит вне ``config/`` и снимков, поэтому откат версии не сбрасывает и не возвращает пароль.
Забытый пароль сбрасывается с машины, где установлена система: ``python -m src.main admin
reset-password`` (доступ к файлам установки и так даёт полный контроль над системой).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path

from src.admin.versioning import AdminError, now_utc

AUTH_FILE = "admin_auth.json"
MIN_ADMIN_PASSWORD_LEN = 8
ITERATIONS = 600_000


def _hash(password: str, salt: bytes, iterations: int) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)


class AdminAuth:
    def __init__(self, admin_dir: Path | str, password_env: str = "SZM_ADMIN_PASSWORD"):
        self.path = Path(admin_dir) / AUTH_FILE
        self.password_env = password_env

    @property
    def mode(self) -> str:
        if os.environ.get(self.password_env):
            return "env"
        return "stored" if self._load() else "open"

    @property
    def protected(self) -> bool:
        return self.mode != "open"

    def _load(self) -> dict | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("hash") else None

    def verify(self, password: str) -> bool:
        """True, если пароль верный или панель открыта."""
        mode = self.mode
        if mode == "open":
            return True
        if mode == "env":
            expected = os.environ[self.password_env]
            return hmac.compare_digest(password.encode("utf-8"), expected.encode("utf-8"))
        data = self._load() or {}
        try:
            salt = bytes.fromhex(data["salt"])
            iterations = int(data["iterations"])
            stored = bytes.fromhex(data["hash"])
        except (KeyError, ValueError):
            return False
        return hmac.compare_digest(_hash(password, salt, iterations), stored)

    def set_password(self, new: str, current: str | None = None) -> None:
        """Задать или сменить пароль. Если пароль уже есть, нужен текущий."""
        if self.mode == "env":
            raise AdminError(
                f"Пароль задан переменной {self.password_env} в .env — меняйте его там"
            )
        if len(new) < MIN_ADMIN_PASSWORD_LEN:
            raise AdminError(f"Пароль должен быть не короче {MIN_ADMIN_PASSWORD_LEN} символов")
        if self.protected and not self.verify(current or ""):
            raise AdminError("Неверный текущий пароль")
        salt = secrets.token_bytes(16)
        data = {
            "scheme": "pbkdf2_sha256",
            "iterations": ITERATIONS,
            "salt": salt.hex(),
            "hash": _hash(new, salt, ITERATIONS).hex(),
            "set_at": now_utc().isoformat(timespec="seconds"),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def remove_password(self, current: str) -> None:
        """Снять пароль из панели (панель снова открыта)."""
        if self.mode == "env":
            raise AdminError(
                f"Пароль задан переменной {self.password_env} в .env — удалите его там"
            )
        if not self.verify(current):
            raise AdminError("Неверный текущий пароль")
        self.reset()

    def reset(self) -> bool:
        """Сброс без проверки (только из командной строки на машине установки)."""
        existed = self.path.exists()
        self.path.unlink(missing_ok=True)
        return existed
