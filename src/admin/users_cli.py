"""Пользователи из командной строки: ``python -m src.main users <команда>``.

Нужны на машине, где установлена система, — например, если администратор забыл пароль и войти
в интерфейс некому. Доступ к командной строке установки и так даёт полный контроль над системой.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from src.admin.users import ROLES, AuthError, UserRepository, generate_password
from src.admin.versioning import configure_stdio
from src.core.settings import load_settings, resolve_path
from src.storage.database import Database


def build_parser(ap: argparse.ArgumentParser) -> None:
    sub = ap.add_subparsers(dest="ucmd", required=True)
    sub.add_parser("list", help="Список пользователей")
    p = sub.add_parser("create", help="Создать пользователя (временный пароль выводится на экран)")
    p.add_argument("--login", required=True)
    p.add_argument("--role", choices=list(ROLES), default="operator")
    p.add_argument("--name", default="")
    p = sub.add_parser("reset-password", help="Выдать временный пароль (выводится на экран)")
    p.add_argument("--login", required=True)
    p = sub.add_parser("set-role", help="Изменить роль")
    p.add_argument("--login", required=True)
    p.add_argument("--role", choices=list(ROLES), required=True)
    for name, help_ in (
        ("unlock", "Снять блокировку после неудачных попыток"),
        ("enable", "Разрешить вход"),
        ("disable", "Запретить вход"),
    ):
        sub.add_parser(name, help=help_).add_argument("--login", required=True)
    p = sub.add_parser(
        "init-admin",
        help="Первый администратор на пустой системе; логин и пароль — в файл, не на экран",
    )
    p.add_argument("--login", default="admin")
    p.add_argument("--name", default="Локальный администратор")
    p.add_argument("--credentials-out", required=True, help="JSON-файл для логина и пароля")


def _repo(settings) -> UserRepository:
    return UserRepository(
        Database.from_settings(settings),
        settings.auth,
        resolve_path(settings.admin.dir) / "auth_log.jsonl",
    )


def run(args: argparse.Namespace) -> int:
    configure_stdio()
    settings = load_settings(getattr(args, "config", None))
    repo = _repo(settings)
    try:
        if args.ucmd == "list":
            for u in repo.list():
                state = "активен" if u.active else "отключён"
                print(f"{u.login:<20} {ROLES[u.role]:<14} {state:<9} {u.full_name}")
            return 0
        if args.ucmd == "init-admin":
            if repo.count():
                print("✖ Пользователи уже есть — первый администратор не нужен")
                return 1
            password = generate_password()
            repo.create(args.login, password, "admin", args.name, True, by="init-admin")
            out = Path(args.credentials_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    {
                        "login": args.login,
                        "password": password,
                        "role": "admin",
                        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            print(f"✔ Администратор «{args.login}» создан; логин и пароль записаны в {out}")
            return 0
        if args.ucmd == "create":
            password = generate_password()
            repo.create(args.login, password, args.role, args.name, True, by="cli")
            print(f"✔ Создан «{args.login}» ({ROLES[args.role]}). Временный пароль: {password}")
            print("При первом входе система попросит сменить его.")
            return 0
        user = repo.by_login(args.login)
        if user is None:
            print(f"✖ Пользователь «{args.login}» не найден")
            return 1
        if args.ucmd == "reset-password":
            print(f"Временный пароль для «{user.login}»: {repo.reset_password(user.id, by='cli')}")
            print("При входе система попросит сменить его.")
        elif args.ucmd == "set-role":
            repo.update(user.id, role=args.role, by="cli")
            print(f"✔ Роль «{user.login}»: {ROLES[args.role]}")
        elif args.ucmd == "unlock":
            repo.update(user.id, unlock=True, by="cli")
            print(f"✔ Блокировка снята: {user.login}")
        elif args.ucmd in ("enable", "disable"):
            repo.update(user.id, active=args.ucmd == "enable", by="cli")
            print(
                f"✔ {'Вход разрешён' if args.ucmd == 'enable' else 'Вход запрещён'}: {user.login}"
            )
        return 0
    except AuthError as exc:
        print(f"✖ {exc}")
        return 1
