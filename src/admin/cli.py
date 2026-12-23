"""Команды администрирования: ``python -m src.main admin <команда>``.

Версии: version | list | history | snapshot | build | inspect | update | rollback
Перенос: export | verify-transfer
Доступ: password-status | set-password | reset-password
"""

from __future__ import annotations

import argparse
import getpass
import os

from src.admin.auth import MIN_ADMIN_PASSWORD_LEN, AdminAuth
from src.admin.transfer import COMPONENTS, export_transfer, verify_installation
from src.admin.transfer_crypto import TransferError
from src.admin.versioning import (
    AdminError,
    VersionManager,
    add_version_commands,
    configure_stdio,
    run_version_command,
)
from src.core.settings import PROJECT_ROOT, Settings, database_url, load_settings, resolve_path


def version_manager(settings: Settings) -> VersionManager:
    url = database_url(settings)
    db = url[len("sqlite:///") :] if url.startswith("sqlite:///") else None
    return VersionManager(
        PROJECT_ROOT,
        admin_dir=resolve_path(settings.admin.dir),
        db_path=db,
        max_snapshots=settings.admin.max_snapshots,
    )


def build_parser(ap: argparse.ArgumentParser) -> None:
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_version_commands(sub)
    p = sub.add_parser("export", help="Создать архив переноса системы")
    p.add_argument(
        "--components",
        default=",".join(k for k, c in COMPONENTS.items() if c.default),
        help=f"Через запятую из: {', '.join(COMPONENTS)}",
    )
    p.add_argument("--out", default=None, help="Каталог (по умолчанию admin.transfer_dir)")
    p.add_argument(
        "--no-encrypt", action="store_true", help="Без шифрования (только без биометрии)"
    )
    p.add_argument("--notes", default="")
    sub.add_parser("verify-transfer", help="Проверить установку после переноса")
    sub.add_parser("password-status", help="Защищён ли раздел администрирования паролем")
    sub.add_parser("set-password", help="Задать или сменить пароль раздела администрирования")
    sub.add_parser("reset-password", help="Снять пароль панели (если забыт)")


def _run_password(cmd: str, auth: AdminAuth) -> int:
    mode = auth.mode
    if cmd == "password-status":
        print(
            {
                "env": f"Пароль задан переменной {auth.password_env} (.env)",
                "stored": f"Пароль задан в панели ({auth.path})",
                "open": "Пароль не задан: раздел открыт без пароля",
            }[mode]
        )
        return 0
    if cmd == "reset-password":
        if mode == "env":
            print(f"✖ Пароль задан переменной {auth.password_env}: удалите строку из .env")
            return 1
        print("✔ Пароль снят" if auth.reset() else "Пароль и так не был задан")
        return 0
    try:
        current = getpass.getpass("Текущий пароль: ") if mode == "stored" else None
        new = getpass.getpass(f"Новый пароль (≥ {MIN_ADMIN_PASSWORD_LEN} символов): ")
        if new != getpass.getpass("Повторите новый пароль: "):
            raise AdminError("Пароли не совпадают")
        auth.set_password(new, current=current)
    except AdminError as exc:
        print(f"✖ {exc}")
        return 1
    print("✔ Пароль сохранён")
    return 0


def run(args: argparse.Namespace) -> int:
    configure_stdio()
    settings = load_settings(getattr(args, "config", None))
    if args.cmd in ("password-status", "set-password", "reset-password"):
        auth = AdminAuth(resolve_path(settings.admin.dir), settings.admin.password_env)
        return _run_password(args.cmd, auth)
    if args.cmd == "export":
        comps = [c.strip() for c in args.components.split(",") if c.strip()]
        password = None
        if not args.no_encrypt:
            password = os.environ.get("SZM_TRANSFER_PASSWORD") or getpass.getpass(
                "Пароль архива (≥ 12 символов): "
            )
        vm = version_manager(settings)
        try:
            res = export_transfer(
                PROJECT_ROOT,
                comps,
                resolve_path(args.out or settings.admin.transfer_dir),
                password=password,
                db_path=vm.db_path,
                key_env=settings.storage.encryption_key_env,
                notes=args.notes,
            )
        except TransferError as exc:
            print(f"✖ {exc}")
            return 1
        print(f"✔ Архив: {res.path} ({res.size / 2**20:.1f} МБ, файлов {res.files})")
        print(f"  Инструмент распаковки: {res.tool_path}")
        for w in res.warnings:
            print("  !", w)
        return 0
    if args.cmd == "verify-transfer":
        rep = verify_installation(PROJECT_ROOT, settings)
        for c in rep["checks"]:
            mark = {True: "✔", False: "✖", None: "·"}[c["ok"]]
            print(f"{mark} {c['check']}: {c['detail']}")
        print("Итог:", "установка готова к работе" if rep["ok"] else "есть ошибки")
        return 0 if rep["ok"] else 1
    return run_version_command(args, version_manager(settings))
