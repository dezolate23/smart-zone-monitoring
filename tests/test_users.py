"""Вход по логину и паролю, роли, блокировки, временные пароли."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from src.admin import users_cli
from src.admin.users import (
    AuthError,
    UserRepository,
    can_open,
    generate_password,
    hash_password,
    verify_password,
)
from src.core.settings import AuthSettings
from src.storage.database import Database
from src.storage.models import User


@pytest.fixture
def repo(tmp_settings, tmp_path):
    return UserRepository(
        Database.from_settings(tmp_settings),
        AuthSettings(max_failed_attempts=3, lockout_minutes=5),
        tmp_path / "auth_log.jsonl",
    )


def test_password_hash_is_not_plaintext():
    h = hash_password("Secret123")
    assert "Secret123" not in h and h.startswith("pbkdf2_sha256$600000$")
    assert verify_password("Secret123", h) and not verify_password("secret123", h)
    assert not verify_password("x", "garbage")


def test_generated_password_is_strong():
    pw = generate_password()
    assert len(pw) == 14 and any(c.isdigit() for c in pw) and any(c.isupper() for c in pw)
    assert not set(pw) & set("0O1lI")


def test_create_validates(repo):
    repo.create("ivanov", "Pass1234", "operator")
    with pytest.raises(AuthError, match="уже занят"):
        repo.create("IVANOV", "Pass1234")  # логин без учёта регистра
    with pytest.raises(AuthError, match="Логин"):
        repo.create("и в", "Pass1234")
    with pytest.raises(AuthError, match="не короче"):
        repo.create("petrov", "Ab1")
    with pytest.raises(AuthError, match="буквы, и цифры"):
        repo.create("petrov", "onlyletters")
    with pytest.raises(AuthError, match="совпадать с логином"):
        repo.create("petrov12", "Petrov12")
    with pytest.raises(AuthError, match="роль"):
        repo.create("petrov", "Pass1234", role="root")


def test_authenticate_and_generic_errors(repo):
    repo.create("ivanov", "Pass1234", "operator", "Иванов И.", must_change_password=False)
    user = repo.authenticate(" Ivanov ", "Pass1234")
    assert user.login == "ivanov" and user.role == "operator" and not user.is_admin
    with pytest.raises(AuthError, match="Неверный логин или пароль"):
        repo.authenticate("ivanov", "wrong123")
    with pytest.raises(AuthError, match="Неверный логин или пароль"):
        repo.authenticate("nobody", "Pass1234")


def test_lockout_and_unlock(repo):
    u = repo.create("ivanov", "Pass1234", must_change_password=False)
    for _ in range(3):
        with pytest.raises(AuthError):
            repo.authenticate("ivanov", "wrong123")
    with pytest.raises(AuthError, match="заблокирована"):
        repo.authenticate("ivanov", "Pass1234")  # даже верный пароль не пускает
    repo.update(u.id, unlock=True)
    assert repo.authenticate("ivanov", "Pass1234").login == "ivanov"


def test_lock_expires(repo):
    u = repo.create("ivanov", "Pass1234", must_change_password=False)
    with repo.db.session() as s:
        s.get(User, u.id).locked_until = datetime.now(timezone.utc) - timedelta(seconds=1)
        s.commit()
    assert repo.authenticate("ivanov", "Pass1234").login == "ivanov"


def test_temporary_password_must_be_changed(repo):
    u = repo.create("ivanov", "Temp1234")
    assert repo.authenticate("ivanov", "Temp1234").must_change_password
    with pytest.raises(AuthError, match="Текущий пароль"):
        repo.change_password(u.id, "wrong123", "Mine5678")
    with pytest.raises(AuthError, match="отличаться"):
        repo.change_password(u.id, "Temp1234", "Temp1234")
    repo.change_password(u.id, "Temp1234", "Mine5678")
    me = repo.authenticate("ivanov", "Mine5678")
    assert not me.must_change_password
    temp = repo.reset_password(u.id, by="admin")
    assert repo.authenticate("ivanov", temp).must_change_password
    with pytest.raises(AuthError):
        repo.authenticate("ivanov", "Mine5678")  # старый пароль больше не действует


def test_last_admin_is_protected(repo):
    a = repo.create("admin", "Admin123", "admin")
    with pytest.raises(AuthError, match="последний администратор"):
        repo.update(a.id, role="operator")
    with pytest.raises(AuthError, match="последний администратор"):
        repo.update(a.id, active=False)
    with pytest.raises(AuthError, match="последний администратор"):
        repo.delete(a.id)
    b = repo.create("admin2", "Admin234", "admin")
    repo.update(a.id, role="operator")  # теперь есть другой администратор
    with pytest.raises(AuthError, match="последний администратор"):
        repo.delete(b.id)


def test_disabled_user_cannot_login(repo):
    repo.create("admin", "Admin123", "admin", must_change_password=False)
    u = repo.create("ivanov", "Pass1234", must_change_password=False)
    repo.update(u.id, active=False)
    with pytest.raises(AuthError, match="отключена"):
        repo.authenticate("ivanov", "Pass1234")
    assert repo.session_user(u.id) is None  # открытый сеанс тоже прерывается


def test_roles_access():
    assert can_open("admin", "users") and can_open("admin", "employees")
    for page in ("dashboard", "analysis", "journal"):
        assert can_open("operator", page)
    for page in ("employees", "zones", "settings", "admin", "users", "experiments"):
        assert not can_open("operator", page)


def test_log_has_no_passwords(repo):
    u = repo.create("ivanov", "Pass1234", must_change_password=False)
    repo.authenticate("ivanov", "Pass1234")
    with pytest.raises(AuthError):
        repo.authenticate("ivanov", "Wrong999")
    repo.reset_password(u.id, new="Temp5678")
    text = repo.log_path.read_text(encoding="utf-8")
    assert "Pass1234" not in text and "Wrong999" not in text and "Temp5678" not in text
    actions = [r["action"] for r in repo.read_log()]
    assert actions[0] == "password_reset" and "login" in actions


def test_cli_init_admin_writes_credentials_file(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"storage:\n  database_url: sqlite:///{(tmp_path / 'u.db').as_posix()}\n"
        f"admin:\n  dir: {(tmp_path / 'adm').as_posix()}\n",
        encoding="utf-8",
    )
    out = tmp_path / "secret" / "admin.json"
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--config")
    users_cli.build_parser(ap)
    args = ap.parse_args(["--config", str(cfg), "init-admin", "--credentials-out", str(out)])
    assert users_cli.run(args) == 0
    creds = json.loads(out.read_text(encoding="utf-8"))
    printed = capsys.readouterr().out
    assert creds["password"] not in printed  # пароль не выводится на экран
    assert creds["login"] == "admin" and creds["role"] == "admin"
    assert users_cli.run(args) == 1  # второй раз — отказ: администратор уже есть
    from src.core.settings import load_settings

    repo = users_cli._repo(load_settings(cfg))
    assert repo.authenticate("admin", creds["password"]).must_change_password
