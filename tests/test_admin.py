"""Администрирование: пакеты обновления, снимки, откат, шифрование и архив переноса.

Все операции выполняются над временным «проектом» в tmp_path — реальная установка не трогается.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from src.admin import transfer_crypto as tc
from src.admin.auth import AdminAuth
from src.admin.transfer import export_transfer
from src.admin.versioning import MANIFEST_NAME, AdminError, VersionManager, read_version
from src.core.settings import load_dotenv


def make_project(root: Path, version: str = "0.1.0", extra: dict[str, str] | None = None) -> Path:
    files = {
        "src/__init__.py": "",
        "src/version.py": f'__version__ = "{version}"\n',
        "src/mod.py": "VALUE = 1\n",
        "pyproject.toml": 'requires-python = ">=3.10"\ndependencies = [\n    "numpy>=1.24",\n]\n',
        "docs/guide.md": "v1\n",
        "config/config.yaml": "a: 1\n",
    }
    files.update(extra or {})
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def make_db(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as con:
        con.execute("CREATE TABLE IF NOT EXISTS t (x INTEGER)")
        con.execute("DELETE FROM t")
        con.execute("INSERT INTO t VALUES (?)", (value,))
        con.commit()


def db_value(path: Path) -> int:
    with closing(sqlite3.connect(path)) as con:
        return con.execute("SELECT x FROM t").fetchone()[0]


def vm_for(root: Path) -> VersionManager:
    return VersionManager(root, health_modules=("src.version", "src.mod"), max_snapshots=5)


@pytest.fixture
def prod(tmp_path: Path) -> Path:
    root = make_project(tmp_path / "prod", extra={"src/old.py": "OLD = True\n"})
    make_db(root / "data" / "szm.db", 1)
    return root


def build(tmp_path: Path, version: str, extra: dict[str, str] | None = None) -> Path:
    dev = make_project(tmp_path / f"dev-{version}", version, extra)
    return vm_for(dev).build_update_package(tmp_path / "dist", notes="тест")


# ---------------------------------------------------------------- пакеты обновления


def test_build_and_inspect_ok(tmp_path, prod):
    pkg = build(tmp_path, "0.2.0", {"src/new.py": "NEW = 1\n"})
    info = vm_for(prod).inspect_package(pkg)
    assert info.ok, info.errors
    assert info.is_upgrade and info.version == "0.2.0" and info.current_version == "0.1.0"
    assert info.files == 6 and not info.deps_changed  # config/ в пакет обновления не входит


def test_confidential_docs_never_packaged_or_deleted(tmp_path, prod):
    secret = "docs/Конфиденциально/Пароли для входа.docx"
    pkg = build(tmp_path, "0.2.0", {secret: "логин и пароль"})
    with zipfile.ZipFile(pkg) as zf:
        assert not any("Конфиденциально" in n for n in zf.namelist())
    (prod / secret).parent.mkdir(parents=True)
    (prod / secret).write_text("пароли на этом компьютере", encoding="utf-8")
    assert vm_for(prod).apply_update(pkg).ok  # обновление удаляет файлы, которых нет в пакете…
    assert (prod / secret).read_text(encoding="utf-8") == "пароли на этом компьютере"  # …но не эти


def test_office_lock_files_not_managed(prod):
    lock = prod / "docs" / "~$ководство.docx"  # Word держит документ открытым
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_bytes(b"owner")
    assert not any("~$" in p for p in vm_for(prod).managed_files())


@pytest.mark.parametrize(
    "kit",
    [
        "перенос на др компьютер/Инструкция по переносу (с паролями).docx",
        "перенос на др компьютер без данных/Установка на новый компьютер (с паролем).docx",
    ],
)
def test_transfer_kit_folder_never_packaged_or_deleted(tmp_path, prod, kit):
    (prod / kit).parent.mkdir(parents=True)
    (prod / kit).write_text("пароль", encoding="utf-8")
    vm = vm_for(prod)
    assert not any("перенос на др компьютер" in p for p in vm.managed_files())
    pkg = build(tmp_path, "0.2.0")
    assert vm.apply_update(pkg).ok
    assert (prod / kit).read_text(encoding="utf-8") == "пароль"


def _rewrite(pkg: Path, out: Path, mutate) -> Path:  # noqa: ANN001
    with zipfile.ZipFile(pkg) as src, zipfile.ZipFile(out, "w") as dst:
        items = {n: src.read(n) for n in src.namelist()}
        mutate(items)
        for n, data in items.items():
            dst.writestr(n, data)
    return out


def test_inspect_rejects_tampering_traversal_and_syntax(tmp_path, prod):
    pkg = build(tmp_path, "0.2.0")
    vm = vm_for(prod)

    def tamper(items):
        items["src/mod.py"] = b"VALUE = 666\n"

    info = vm.inspect_package(_rewrite(pkg, tmp_path / "t1.zip", tamper))
    assert any("Контрольная сумма" in e for e in info.errors)

    def traversal(items):
        items["../evil.py"] = b"x = 1\n"

    info = vm.inspect_package(_rewrite(pkg, tmp_path / "t2.zip", traversal))
    assert any("Недопустимый путь" in e for e in info.errors)

    bad = build(tmp_path, "0.3.0", {"src/broken.py": "def f(:\n"})
    info = vm.inspect_package(bad)
    assert any("Синтаксическая ошибка src/broken.py" in e for e in info.errors)

    with pytest.raises(AdminError):
        vm.apply_update(bad)
    assert read_version(prod) == "0.1.0"


def test_snapshot_is_not_an_update_package(tmp_path, prod):
    snap = vm_for(prod).create_snapshot("x")
    info = vm_for(prod).inspect_package(snap.path)
    assert not info.ok and "не пакет обновления" in info.errors[0]


# ---------------------------------------------------------------- обновление и откат


def test_update_replaces_code_keeps_config_and_data(tmp_path, prod):
    (prod / "config" / "config.yaml").write_text("a: 42\n", encoding="utf-8")
    pkg = build(tmp_path, "0.2.0", {"src/mod.py": "VALUE = 2\n", "src/new.py": "NEW = 1\n"})
    vm = vm_for(prod)
    res = vm.apply_update(pkg)
    assert res.ok and res.restart_required and not res.rolled_back, res.log
    assert read_version(prod) == "0.2.0"
    assert (prod / "src" / "mod.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (prod / "src" / "new.py").exists()
    assert not (prod / "src" / "old.py").exists()  # удалённый в новой версии модуль убран
    assert (prod / "config" / "config.yaml").read_text(encoding="utf-8") == "a: 42\n"
    assert db_value(prod / "data" / "szm.db") == 1
    snaps = vm.list_snapshots()
    assert len(snaps) == 1 and snaps[0].version == "0.1.0" and snaps[0].includes_db
    assert vm.history()[0]["action"] == "update" and vm.history()[0]["ok"]
    assert (prod / "data" / "admin" / "szm_recovery.py").exists()


def test_failed_health_check_rolls_back_automatically(tmp_path, prod):
    pkg = build(tmp_path, "0.2.0", {"src/mod.py": "raise RuntimeError('сломано')\n"})
    res = vm_for(prod).apply_update(pkg)
    assert not res.ok and res.rolled_back
    assert "сломано" in "\n".join(res.log)
    assert read_version(prod) == "0.1.0"
    assert (prod / "src" / "mod.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (prod / "src" / "old.py").exists()


def test_same_version_requires_explicit_flag(tmp_path, prod):
    pkg = build(tmp_path, "0.1.0", {"src/mod.py": "VALUE = 5\n"})
    vm = vm_for(prod)
    with pytest.raises(AdminError, match="не новее"):
        vm.apply_update(pkg)
    assert vm.apply_update(pkg, allow_downgrade=True).ok


def test_rollback_restores_code_config_and_db(tmp_path, prod):
    vm = vm_for(prod)
    base = vm.create_snapshot("исходное")
    assert vm.apply_update(build(tmp_path, "0.2.0", {"src/mod.py": "VALUE = 2\n"})).ok
    (prod / "config" / "config.yaml").write_text("a: 2\n", encoding="utf-8")
    make_db(prod / "data" / "szm.db", 2)

    res = vm.rollback(base.id, restore_config=True, restore_db=True)
    assert res.ok, res.log
    assert read_version(prod) == "0.1.0"
    assert (prod / "src" / "mod.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (prod / "config" / "config.yaml").read_text(encoding="utf-8") == "a: 1\n"
    assert db_value(prod / "data" / "szm.db") == 1
    # страховочный снимок позволяет отменить откат
    safety = vm.get_snapshot(res.snapshot_id)
    assert safety.version == "0.2.0" and safety.includes_db
    assert vm.rollback(safety.id, restore_db=True).ok
    assert read_version(prod) == "0.2.0" and db_value(prod / "data" / "szm.db") == 2


def test_rollback_without_db_flag_keeps_current_data(tmp_path, prod):
    vm = vm_for(prod)
    base = vm.create_snapshot()
    make_db(prod / "data" / "szm.db", 7)
    assert vm.rollback(base.id).ok
    assert db_value(prod / "data" / "szm.db") == 7


def test_lock_prevents_concurrent_operations(tmp_path, prod):
    vm = vm_for(prod)
    snap = vm.create_snapshot()
    (vm.admin_dir / ".lock").write_text("1")
    with pytest.raises(AdminError, match="Уже выполняется"):
        vm.rollback(snap.id)


def test_snapshot_retention(prod):
    vm = vm_for(prod)
    vm.max_snapshots = 2
    ids = [vm.create_snapshot(str(i), include_db=False).id for i in range(4)]
    assert [s.id for s in vm.list_snapshots()] == ids[:-3:-1]


def test_recovery_script_works_standalone(prod):
    vm = vm_for(prod)
    snap = vm.create_snapshot("для аварии")
    script = prod / "data" / "admin" / "szm_recovery.py"
    out = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(script), "list"],  # -I: без src в sys.path
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert out.returncode == 0, out.stderr
    assert snap.id in out.stdout


# ---------------------------------------------------------------- шифрование и перенос


def test_encrypt_roundtrip_wrong_password_and_tampering(tmp_path):
    src = tmp_path / "plain.bin"
    src.write_bytes(os.urandom(3500))
    enc, dec = tmp_path / "x.enc", tmp_path / "x.out"
    pw = "правильный-пароль-123"
    tc.encrypt_file(src, enc, pw, chunk_size=1000, iterations=1000)
    assert tc.is_encrypted(enc) and not tc.is_encrypted(src)
    tc.decrypt_file(enc, dec, pw)
    assert dec.read_bytes() == src.read_bytes()

    with pytest.raises(tc.TransferError, match="Неверный пароль"):
        tc.decrypt_file(enc, dec, "неправильный-пароль")
    assert not dec.exists()  # частично расшифрованный файл не остаётся

    data = enc.read_bytes()
    truncated = tmp_path / "trunc.enc"
    truncated.write_bytes(data[: len(data) - (12 + 4 + 500 + 16)])  # без последнего блока
    with pytest.raises(tc.TransferError):
        tc.decrypt_file(truncated, dec, pw)
    flipped = bytearray(data)
    flipped[-5] ^= 0xFF
    (tmp_path / "flip.enc").write_bytes(bytes(flipped))
    with pytest.raises(tc.TransferError, match="повреждён"):
        tc.decrypt_file(tmp_path / "flip.enc", dec, pw)
    with pytest.raises(tc.TransferError, match="не короче"):
        tc.encrypt_file(src, enc, "короткий")


def _biometric_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as con:
        con.executescript(
            "CREATE TABLE employees (id INTEGER PRIMARY KEY);"
            "CREATE TABLE face_templates (id INTEGER PRIMARY KEY, encrypted INTEGER);"
            "CREATE TABLE events (event_id TEXT);"
            "INSERT INTO employees VALUES (1);"
            "INSERT INTO face_templates VALUES (1, 0), (2, 0);"
        )
        con.commit()


def test_export_unpack_verify(tmp_path, prod):
    db = prod / "data" / "szm.db"
    db.unlink()
    _biometric_db(db)
    (prod / "models").mkdir()
    (prod / "models" / "w.onnx").write_bytes(b"\x00" * 2048)
    (prod / ".env").write_text("SZM_ADMIN_PASSWORD=secret\n", encoding="utf-8")
    out = tmp_path / "transfer"
    comps = ["code", "config", "models", "database"]
    with pytest.raises(tc.TransferError, match="биометрические"):
        export_transfer(prod, comps, out, db_path=db)

    pw = "очень-длинный-пароль"
    res = export_transfer(prod, comps, out, password=pw, db_path=db, notes="тест")
    assert res.encrypted and res.path.name.endswith(".zip.enc") and res.tool_path.exists()
    assert not list(out.glob("*.partial"))

    dest = tmp_path / "new-machine"
    rep = tc.unpack(res.path, dest, pw)
    assert rep["ok"] and rep["checked"] == res.files
    m = rep["manifest"]
    assert m["version"] == "0.1.0" and m["contains_biometrics"] and m["templates"] == 2
    assert (dest / "src" / "mod.py").exists() and (dest / "models" / "w.onnx").exists()
    assert (dest / "data" / "szm.db").exists() and (dest / "ПЕРЕНОС_README.txt").exists()
    assert not (dest / ".env").exists()  # секреты не переносятся в архиве

    (dest / "src" / "mod.py").write_text("VALUE = 3\n", encoding="utf-8")
    assert tc.verify_tree(dest)["mismatched"] == ["src/mod.py"]
    with pytest.raises(tc.TransferError, match="не пуст"):
        tc.unpack(res.path, dest, pw)


def test_export_without_biometrics_can_be_plain(tmp_path, prod):
    res = export_transfer(prod, ["code", "config"], tmp_path / "t")
    assert not res.encrypted and res.path.suffix == ".zip"
    with zipfile.ZipFile(res.path) as zf:
        manifest = json.loads(zf.read(tc.TRANSFER_MANIFEST))
        assert MANIFEST_NAME not in zf.namelist()
    assert not manifest["contains_biometrics"] and "data/szm.db" not in manifest["files"]


def test_safe_extract_rejects_traversal(tmp_path):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../outside.txt", "x")
    with pytest.raises(tc.TransferError, match="недопустимые пути"):
        tc.safe_extract(evil, tmp_path / "dest")
    assert not (tmp_path / "outside.txt").exists()


def test_load_dotenv_does_not_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# комментарий\nSZM_T1=from_file\nSZM_T2='quoted'\nSZM_T3=\n", encoding="utf-8")
    monkeypatch.setenv("SZM_T1", "from_env")
    monkeypatch.delenv("SZM_T2", raising=False)
    monkeypatch.delenv("SZM_T3", raising=False)
    load_dotenv(env)
    assert os.environ["SZM_T1"] == "from_env"
    assert os.environ["SZM_T2"] == "quoted"
    assert "SZM_T3" not in os.environ
    monkeypatch.delenv("SZM_T2")


def test_admin_auth_open_set_change_remove(tmp_path, monkeypatch):
    monkeypatch.delenv("SZM_T_ADMIN", raising=False)
    auth = AdminAuth(tmp_path / "admin", "SZM_T_ADMIN")
    assert auth.mode == "open" and not auth.protected and auth.verify("")
    with pytest.raises(AdminError, match="не короче"):
        auth.set_password("short")
    auth.set_password("first-pass")
    assert auth.mode == "stored"
    assert auth.verify("first-pass") and not auth.verify("wrong-pass")
    assert "first-pass" not in auth.path.read_text(encoding="utf-8")  # только хэш
    with pytest.raises(AdminError, match="текущий"):
        auth.set_password("second-pass", current="wrong-pass")
    auth.set_password("second-pass", current="first-pass")
    assert auth.verify("second-pass") and not auth.verify("first-pass")
    with pytest.raises(AdminError, match="текущий"):
        auth.remove_password("first-pass")
    auth.remove_password("second-pass")
    assert auth.mode == "open"


def test_admin_auth_env_has_priority(tmp_path, monkeypatch):
    auth = AdminAuth(tmp_path / "admin", "SZM_T_ADMIN")
    auth.set_password("stored-pass")
    monkeypatch.setenv("SZM_T_ADMIN", "env-pass")
    assert auth.mode == "env"
    assert auth.verify("env-pass") and not auth.verify("stored-pass")
    with pytest.raises(AdminError, match=".env"):
        auth.set_password("other-pass", current="env-pass")
    monkeypatch.delenv("SZM_T_ADMIN")
    assert auth.reset() and auth.mode == "open"


def test_admin_auth_survives_rollback(prod, monkeypatch):
    monkeypatch.delenv("SZM_T_ADMIN", raising=False)
    vm = vm_for(prod)
    snap = vm.create_snapshot("до пароля")
    auth = AdminAuth(vm.admin_dir, "SZM_T_ADMIN")
    auth.set_password("kept-pass")
    assert vm.rollback(snap.id, restore_config=True, run_health_check=False).ok
    assert auth.verify("kept-pass") and auth.mode == "stored"
