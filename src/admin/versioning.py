"""Управление версиями программы: снимки, пакеты обновления, обновление и откат.

Модуль намеренно использует только стандартную библиотеку Python: при каждом снимке его копия
кладётся в ``data/admin/szm_recovery.py``. Если обновлённый код не запускается вовсе, откат
выполняется этой копией, не импортируя ничего из ``src``:

    python data/admin/szm_recovery.py list
    python data/admin/szm_recovery.py rollback <id снимка>

Обычный вызов: ``python -m src.main admin ...`` (см. ``src/admin/cli.py``).

Что считается «программой» (заменяется при обновлении и откате) — ``MANAGED_PATHS``.
Конфигурация, база данных, модели, видео и результаты обновлением НЕ затрагиваются;
конфигурация и БД сохраняются в снимок и восстанавливаются только по явному запросу.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

MANAGED_PATHS: tuple[str, ...] = (
    "src",
    "scripts",
    "benchmarks",
    "tests",
    "docs",
    ".streamlit",
    "pyproject.toml",
    "README.md",
    "CHANGELOG.md",
    "Dockerfile",
    "docker-compose.yml",
    ".env.example",
    ".gitignore",
    "Запустить систему.bat",
    "Остановить систему.bat",
)
CONFIG_PATHS: tuple[str, ...] = ("config",)
# docs/Конфиденциально — документы с паролями: не попадают ни в пакеты обновления, ни в снимки,
# ни в архив переноса, и обновление/откат их не удаляет (они вне управляемых файлов)
CONFIDENTIAL_DIR = "Конфиденциально"
# Папки с готовыми архивами переноса и инструкциями с паролями (в корне проекта, вне управляемых
# путей): полный перенос и комплект без данных
TRANSFER_KIT_DIR = "перенос на др компьютер"
CLEAN_KIT_DIR = "перенос на др компьютер без данных"
# комплект переноса от 03.12 (программа + справочники, инструкции, роли, библиотеки)
KIT_3_12_DIR = "Перенос программы Определение зон 3_12"
EXCLUDED_PARTS = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        CONFIDENTIAL_DIR,
        TRANSFER_KIT_DIR,
        CLEAN_KIT_DIR,
        KIT_3_12_DIR,
    }
)
EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".bak")

UPDATE_KIND = "szm-update"
SNAPSHOT_KIND = "szm-snapshot"
MANIFEST_NAME = "szm_manifest.json"
DB_ARCNAME = "_data/szm.db"
VERSION_FILE = "src/version.py"
RECOVERY_SCRIPT = "szm_recovery.py"
RESTART_EXIT_CODE = 75  # код выхода «перезапусти меня» для супервизора `szm ui`
DEFAULT_HEALTH_MODULES: tuple[str, ...] = (
    "src.version",
    "src.core.settings",
    "src.core.services",
    "src.core.pipeline",
    "src.api.main",
    "src.admin.versioning",
    "src.admin.transfer",
)
_VERSION_RE = re.compile(r"""__version__\s*=\s*["']([^"']+)["']""")
_LOCK_STALE_SECONDS = 3600


class AdminError(RuntimeError):
    """Ошибка административной операции (сообщение показывается пользователю)."""


# ---------------------------------------------------------------- утилиты


def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def parse_version_text(text: str) -> str | None:
    m = _VERSION_RE.search(text)
    return m.group(1) if m else None


def read_version(root: Path) -> str:
    path = Path(root) / VERSION_FILE
    if not path.is_file():
        return "0.0.0"
    return parse_version_text(path.read_text(encoding="utf-8")) or "0.0.0"


def version_key(version: str) -> tuple[int, int, int]:
    """«1.4.2-rc1» → (1, 4, 2). Суффиксы игнорируются: сравниваются только числа."""
    nums = [int(x) for x in re.findall(r"\d+", version.split("+")[0].split("-")[0])[:3]]
    while len(nums) < 3:
        nums.append(0)
    return nums[0], nums[1], nums[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _excluded(rel: PurePosixPath) -> bool:
    return (
        any(p in EXCLUDED_PARTS for p in rel.parts)
        or rel.suffix in EXCLUDED_SUFFIXES
        or rel.name.startswith("~$")  # файл блокировки открытого документа Office
    )


def iter_tree(root: Path, rel_paths: Iterable[str]) -> Iterator[str]:
    """Относительные POSIX-пути файлов внутри перечисленных путей (без кэшей и .pyc)."""
    root = Path(root)
    for rel in rel_paths:
        p = root / rel
        if p.is_file():
            if not _excluded(PurePosixPath(rel)):
                yield PurePosixPath(rel).as_posix()
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    r = PurePosixPath(f.relative_to(root).as_posix())
                    if not _excluded(r):
                        yield r.as_posix()


def is_safe_member(name: str, allowed_roots: Iterable[str]) -> bool:
    """Защита от path traversal: только относительные пути внутри разрешённых корней."""
    if not name or "\\" in name or ":" in name:
        return False
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        return False
    return p.parts[0] in set(allowed_roots)


def managed_roots() -> set[str]:
    return {PurePosixPath(p).parts[0] for p in MANAGED_PATHS}


def dependencies_from_pyproject(text: str) -> list[str]:
    """Список [project].dependencies без tomllib (его нет в Python 3.10)."""
    m = re.search(r"^dependencies\s*=\s*\[(.*?)\]", text, re.S | re.M)
    return sorted(re.findall(r"""["']([^"']+)["']""", m.group(1))) if m else []


def requires_python_from_pyproject(text: str) -> str | None:
    m = re.search(r"""^requires-python\s*=\s*["']([^"']+)["']""", text, re.M)
    return m.group(1) if m else None


def python_satisfies(spec: str | None, info: tuple[int, int] | None = None) -> bool:
    """Проверяет только нижнюю границу вида «>=3.10» (других ограничений проект не задаёт)."""
    if not spec:
        return True
    m = re.search(r">=\s*(\d+)\.(\d+)", spec)
    if not m:
        return True
    have = info or sys.version_info[:2]
    return tuple(have) >= (int(m.group(1)), int(m.group(2)))


def sqlite_backup(src: Path, dst: Path) -> None:
    """Согласованная копия SQLite через backup API: работает при открытых соединениях и WAL."""
    with (
        contextlib.closing(sqlite3.connect(str(src))) as s,
        contextlib.closing(sqlite3.connect(str(dst))) as d,
    ):
        s.backup(d)


# ---------------------------------------------------------------- модели результатов


@dataclass
class PackageInfo:
    path: str
    current_version: str
    kind: str = ""
    version: str = "?"
    created_at: str = ""
    notes: str = ""
    files: int = 0
    requires_python: str | None = None
    dependencies: list[str] = field(default_factory=list)
    deps_changed: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def is_upgrade(self) -> bool:
        return version_key(self.version) > version_key(self.current_version)


@dataclass
class SnapshotInfo:
    id: str
    path: str
    version: str
    created_at: str
    label: str
    files: int
    includes_config: bool
    includes_db: bool
    size: int


@dataclass
class OperationResult:
    ok: bool
    action: str
    message: str
    from_version: str
    to_version: str
    snapshot_id: str | None = None
    rolled_back: bool = False
    restart_required: bool = False
    deps_changed: bool = False
    log: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- менеджер версий


class VersionManager:
    """Снимки, пакеты обновлений, обновление и откат для каталога установки ``root``."""

    def __init__(
        self,
        root: Path | str,
        admin_dir: Path | str | None = None,
        db_path: Path | str | None = None,
        health_modules: Iterable[str] = DEFAULT_HEALTH_MODULES,
        max_snapshots: int | None = 10,
        python: str = sys.executable,
    ):
        self.root = Path(root).resolve()
        self.admin_dir = Path(admin_dir) if admin_dir else self.root / "data" / "admin"
        self.snapshots_dir = self.admin_dir / "snapshots"
        self.history_path = self.admin_dir / "history.jsonl"
        self.db_path = Path(db_path) if db_path else self.root / "data" / "szm.db"
        self.health_modules = tuple(health_modules)
        self.max_snapshots = max_snapshots
        self.python = python

    # ----- сведения
    def current_version(self) -> str:
        return read_version(self.root)

    def managed_files(self) -> list[str]:
        return list(iter_tree(self.root, MANAGED_PATHS))

    def config_files(self) -> list[str]:
        return list(iter_tree(self.root, CONFIG_PATHS))

    def _pyproject_text(self) -> str:
        p = self.root / "pyproject.toml"
        return p.read_text(encoding="utf-8") if p.is_file() else ""

    # ----- журнал операций
    def _log(self, entry: dict) -> None:
        self.admin_dir.mkdir(parents=True, exist_ok=True)
        entry = {"time": now_utc().isoformat(timespec="seconds"), **entry}
        with open(self.history_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _log_result(self, res: OperationResult) -> None:
        self._log({k: v for k, v in asdict(res).items() if k != "log"})

    def history(self, limit: int = 100) -> list[dict]:
        if not self.history_path.is_file():
            return []
        rows = []
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                rows.append(json.loads(line))
        return rows[::-1][:limit]

    # ----- блокировка: одна операция за раз
    @contextlib.contextmanager
    def _lock(self) -> Iterator[None]:
        self.admin_dir.mkdir(parents=True, exist_ok=True)
        lock = self.admin_dir / ".lock"
        if lock.exists() and time.time() - lock.stat().st_mtime > _LOCK_STALE_SECONDS:
            lock.unlink(missing_ok=True)  # осталась после аварийного завершения
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise AdminError("Уже выполняется другая операция обновления или отката") from exc
        try:
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            yield
        finally:
            lock.unlink(missing_ok=True)

    # ----- пакет обновления
    def build_update_package(self, out_dir: Path | str | None = None, notes: str = "") -> Path:
        """Собирает пакет обновления из текущего кода (делается на машине разработчика)."""
        version = self.current_version()
        out = Path(out_dir) if out_dir else self.root / "dist"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"szm-update-{version}.zip"
        files = self.managed_files()
        if VERSION_FILE not in files:
            raise AdminError(f"Не найден {VERSION_FILE}")
        pyproject = self._pyproject_text()
        manifest = {
            "kind": UPDATE_KIND,
            "format": 1,
            "version": version,
            "created_at": now_utc().isoformat(timespec="seconds"),
            "notes": notes,
            "requires_python": requires_python_from_pyproject(pyproject),
            "dependencies": dependencies_from_pyproject(pyproject),
            "files": {rel: sha256_file(self.root / rel) for rel in files},
        }
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for rel in files:
                zf.write(self.root / rel, rel)
            zf.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=1))
        return path

    def inspect_package(self, package: Path | str) -> PackageInfo:
        """Полная проверка пакета до применения: манифест, пути, хэши, синтаксис, версия Python."""
        info = PackageInfo(path=str(package), current_version=self.current_version())
        try:
            zf = zipfile.ZipFile(package)
        except (zipfile.BadZipFile, OSError) as exc:
            info.errors.append(f"Файл не является ZIP-архивом: {exc}")
            return info
        with zf:
            names = {n for n in zf.namelist() if not n.endswith("/")}
            if MANIFEST_NAME not in names:
                info.errors.append(f"В пакете нет манифеста {MANIFEST_NAME}")
                return info
            try:
                manifest = json.loads(zf.read(MANIFEST_NAME))
            except json.JSONDecodeError as exc:
                info.errors.append(f"Манифест повреждён: {exc}")
                return info
            info.kind = manifest.get("kind", "")
            if info.kind != UPDATE_KIND:
                info.errors.append(
                    f"Это не пакет обновления (kind={info.kind!r}). Снимки восстанавливаются "
                    "через «Откат», архивы переноса — через инструкцию по переносу."
                )
                return info
            info.version = str(manifest.get("version", "?"))
            info.created_at = manifest.get("created_at", "")
            info.notes = manifest.get("notes", "")
            info.requires_python = manifest.get("requires_python")
            info.dependencies = sorted(manifest.get("dependencies") or [])
            files: dict[str, str] = manifest.get("files") or {}
            info.files = len(files)
            roots = managed_roots()
            for name in sorted(names - {MANIFEST_NAME}):
                if not is_safe_member(name, roots):
                    info.errors.append(f"Недопустимый путь в пакете: {name}")
                elif name not in files:
                    info.errors.append(f"Файл не описан в манифесте: {name}")
            for rel, digest in files.items():
                if not is_safe_member(rel, roots):
                    info.errors.append(f"Недопустимый путь в манифесте: {rel}")
                    continue
                if rel not in names:
                    info.errors.append(f"Файл из манифеста отсутствует в пакете: {rel}")
                    continue
                data = zf.read(rel)
                if hashlib.sha256(data).hexdigest() != digest:
                    info.errors.append(f"Контрольная сумма не совпадает: {rel}")
                    continue
                if rel.endswith(".py"):
                    try:
                        compile(data, rel, "exec")
                    except SyntaxError as exc:
                        info.errors.append(f"Синтаксическая ошибка {rel}:{exc.lineno}: {exc.msg}")
                if rel == VERSION_FILE:
                    file_version = parse_version_text(data.decode("utf-8", "replace"))
                    if file_version != info.version:
                        info.errors.append(
                            f"Версия в манифесте ({info.version}) не совпадает с {VERSION_FILE} "
                            f"({file_version})"
                        )
            if VERSION_FILE not in files:
                info.errors.append(f"В пакете нет {VERSION_FILE}")
        if not python_satisfies(info.requires_python):
            info.errors.append(
                f"Пакет требует Python {info.requires_python}, установлен "
                f"{sys.version_info.major}.{sys.version_info.minor}"
            )
        info.deps_changed = info.dependencies != dependencies_from_pyproject(self._pyproject_text())
        if info.deps_changed:
            info.warnings.append(
                "Изменился список зависимостей: после обновления нужно установить зависимости."
            )
        if not info.is_upgrade:
            info.warnings.append(
                f"Версия пакета {info.version} не новее установленной {info.current_version}."
            )
        return info

    # ----- снимки
    def create_snapshot(
        self, label: str = "", include_config: bool = True, include_db: bool = True
    ) -> SnapshotInfo:
        """Снимок текущего кода (+ конфигурация и согласованная копия БД)."""
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        version = self.current_version()
        base = f"{now_utc():%Y%m%d-%H%M%S}-v{version}"
        sid, n = base, 1
        while (self.snapshots_dir / f"{sid}.zip").exists():
            n += 1
            sid = f"{base}-{n}"
        path = self.snapshots_dir / f"{sid}.zip"
        code = self.managed_files()
        cfg = self.config_files() if include_config else []
        db_included = False
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for rel in code + cfg:
                zf.write(self.root / rel, rel)
            if include_db and self.db_path.is_file():
                with tempfile.TemporaryDirectory() as td:
                    tmp = Path(td) / "szm.db"
                    sqlite_backup(self.db_path, tmp)
                    zf.write(tmp, DB_ARCNAME)
                db_included = True
            manifest = {
                "kind": SNAPSHOT_KIND,
                "format": 1,
                "id": sid,
                "version": version,
                "label": label,
                # микросекунды: порядок снимков, созданных в одну секунду, должен сохраняться
                "created_at": now_utc().isoformat(timespec="microseconds"),
                "code_files": code,
                "config_files": cfg,
                "includes_db": db_included,
            }
            zf.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=1))
        self.install_recovery_tool()
        self._log({"action": "snapshot", "ok": True, "snapshot_id": sid, "label": label})
        self.prune_snapshots(keep_ids={sid})
        return self._snapshot_info(path, manifest)

    @staticmethod
    def _snapshot_info(path: Path, m: dict) -> SnapshotInfo:
        return SnapshotInfo(
            id=m["id"],
            path=str(path),
            version=m.get("version", "?"),
            created_at=m.get("created_at", ""),
            label=m.get("label", ""),
            files=len(m.get("code_files", [])),
            includes_config=bool(m.get("config_files")),
            includes_db=bool(m.get("includes_db")),
            size=path.stat().st_size,
        )

    def list_snapshots(self) -> list[SnapshotInfo]:
        """Снимки, новые первыми (по времени создания из манифеста)."""
        out = []
        for path in self.snapshots_dir.glob("*.zip"):
            try:
                with zipfile.ZipFile(path) as zf:
                    m = json.loads(zf.read(MANIFEST_NAME))
                if m.get("kind") == SNAPSHOT_KIND:
                    out.append(self._snapshot_info(path, m))
            except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, OSError):
                continue
        return sorted(out, key=lambda s: s.created_at, reverse=True)

    def get_snapshot(self, snapshot_id: str) -> SnapshotInfo:
        for s in self.list_snapshots():
            if s.id == snapshot_id:
                return s
        raise AdminError(f"Снимок {snapshot_id} не найден")

    def prune_snapshots(self, keep_ids: set[str] | None = None) -> list[str]:
        if not self.max_snapshots:
            return []
        removed = []
        snaps = self.list_snapshots()  # новые первыми
        for s in snaps[self.max_snapshots :]:
            if keep_ids and s.id in keep_ids:
                continue
            Path(s.path).unlink(missing_ok=True)
            removed.append(s.id)
        return removed

    def delete_snapshot(self, snapshot_id: str) -> None:
        Path(self.get_snapshot(snapshot_id).path).unlink(missing_ok=True)
        self._log({"action": "delete_snapshot", "ok": True, "snapshot_id": snapshot_id})

    def install_recovery_tool(self) -> Path:
        """Копия этого модуля вне заменяемых путей — для отката, если новый код сломан."""
        dst = self.admin_dir / RECOVERY_SCRIPT
        src = Path(__file__).resolve()
        if src != dst.resolve() and (not dst.exists() or dst.read_bytes() != src.read_bytes()):
            self.admin_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        return dst

    # ----- замена файлов
    def _write_code(self, zf: zipfile.ZipFile, files: list[str]) -> int:
        """Приводит управляемые пути к набору ``files`` из архива (лишние файлы удаляются)."""
        roots = managed_roots()
        bad = [f for f in files if not is_safe_member(f, roots)]
        if bad:
            raise AdminError(f"Недопустимые пути: {bad[:3]}")
        target = set(files)
        for rel in set(self.managed_files()) - target:
            (self.root / rel).unlink(missing_ok=True)
        for rel in files:
            self._extract(zf, rel)
        self._cleanup()
        return len(files)

    def _extract(self, zf: zipfile.ZipFile, rel: str) -> None:
        dest = self.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(rel) as src, open(dest, "wb") as out:
            shutil.copyfileobj(src, out)

    def _cleanup(self) -> None:
        """Удаляет __pycache__ (устаревший байткод) и опустевшие каталоги в управляемых путях."""
        for rel in MANAGED_PATHS:
            p = self.root / rel
            if not p.is_dir():
                continue
            for cache in list(p.rglob("__pycache__")):
                shutil.rmtree(cache, ignore_errors=True)
            for d in sorted((x for x in p.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
                with contextlib.suppress(OSError):
                    d.rmdir()  # удаляется только пустой каталог

    def _restore_from_snapshot(
        self, snapshot_path: Path, restore_config: bool, restore_db: bool
    ) -> list[str]:
        log = []
        with zipfile.ZipFile(snapshot_path) as zf:
            m = json.loads(zf.read(MANIFEST_NAME))
            if m.get("kind") != SNAPSHOT_KIND:
                raise AdminError("Файл не является снимком версии")
            n = self._write_code(zf, list(m.get("code_files", [])))
            log.append(f"Восстановлено файлов программы: {n}")
            if restore_config:
                cfg = [f for f in m.get("config_files", []) if is_safe_member(f, CONFIG_PATHS)]
                for rel in cfg:
                    self._extract(zf, rel)
                log.append(f"Восстановлено файлов конфигурации: {len(cfg)}")
            if restore_db:
                if not m.get("includes_db"):
                    log.append("В снимке нет базы данных — БД не изменена")
                else:
                    with tempfile.TemporaryDirectory() as td:
                        tmp = Path(td) / "szm.db"
                        with zf.open(DB_ARCNAME) as src, open(tmp, "wb") as out:
                            shutil.copyfileobj(src, out)
                        self.db_path.parent.mkdir(parents=True, exist_ok=True)
                        sqlite_backup(tmp, self.db_path)
                    log.append("База данных восстановлена из снимка")
        return log

    # ----- проверка работоспособности
    def health_check(self) -> tuple[bool, str]:
        """Импорт ключевых модулей в отдельном процессе (текущий процесс не затрагивается)."""
        code = (
            "import importlib, sys\n"
            "for m in sys.argv[1:]:\n"
            "    importlib.import_module(m)\n"
            "print('OK:', len(sys.argv) - 1, 'модулей')\n"
        )
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
        env["PYTHONPATH"] = os.pathsep.join([str(self.root), env.get("PYTHONPATH", "")]).strip(
            os.pathsep
        )
        try:
            proc = subprocess.run(
                [self.python, "-c", code, *self.health_modules],
                cwd=self.root,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"Проверка не выполнена: {exc}"
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip()[-4000:]

    def install_dependencies(self) -> tuple[bool, str]:
        """pip install -e <root> — нужен, если пакет изменил список зависимостей."""
        try:
            proc = subprocess.run(
                [self.python, "-m", "pip", "install", "-e", str(self.root)],
                cwd=self.root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=1800,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, str(exc)
        ok = proc.returncode == 0
        self._log({"action": "install_dependencies", "ok": ok})
        return ok, (proc.stdout + proc.stderr).strip()[-6000:]

    # ----- обновление
    def apply_update(
        self,
        package: Path | str,
        allow_downgrade: bool = False,
        run_health_check: bool = True,
    ) -> OperationResult:
        """Снимок → замена файлов → проверка; при любой ошибке — автоматический откат."""
        info = self.inspect_package(package)
        if info.errors:
            raise AdminError("Пакет не прошёл проверку: " + "; ".join(info.errors[:5]))
        if not info.is_upgrade and not allow_downgrade:
            raise AdminError(
                f"Версия пакета {info.version} не новее установленной {info.current_version}. "
                "Для повторной установки или понижения версии включите соответствующий флаг."
            )
        with self._lock():
            from_v = self.current_version()
            snap = self.create_snapshot(f"Перед обновлением {from_v} → {info.version}")
            log = [f"Создан снимок {snap.id}"]
            try:
                with zipfile.ZipFile(package) as zf:
                    files = sorted(json.loads(zf.read(MANIFEST_NAME))["files"])
                    log.append(f"Установлено файлов: {self._write_code(zf, files)}")
                if run_health_check:
                    ok, out = self.health_check()
                    log.append(f"Проверка после обновления: {out}")
                    if not ok:
                        raise AdminError("проверка работоспособности не пройдена")
            except Exception as exc:  # noqa: BLE001 — любая ошибка должна вести к откату
                log.append(f"Ошибка: {exc}. Автоматический откат к снимку {snap.id}")
                log += self._restore_from_snapshot(Path(snap.path), False, False)
                res = OperationResult(
                    ok=False,
                    action="update",
                    message=f"Обновление до {info.version} не выполнено ({exc}); "
                    f"восстановлена версия {from_v}",
                    from_version=from_v,
                    to_version=from_v,
                    snapshot_id=snap.id,
                    rolled_back=True,
                    log=log,
                )
                self._log_result(res)
                return res
            res = OperationResult(
                ok=True,
                action="update",
                message=f"Версия {from_v} обновлена до {info.version}",
                from_version=from_v,
                to_version=info.version,
                snapshot_id=snap.id,
                restart_required=True,
                deps_changed=info.deps_changed,
                log=log,
            )
            self._log_result(res)
            return res

    # ----- откат
    def rollback(
        self,
        snapshot_id: str,
        restore_config: bool = False,
        restore_db: bool = False,
        run_health_check: bool = True,
    ) -> OperationResult:
        """Возврат к снимку. Перед откатом снимается текущее состояние — откат тоже обратим."""
        snap = self.get_snapshot(snapshot_id)
        with self._lock():
            from_v = self.current_version()
            pyproject_before = dependencies_from_pyproject(self._pyproject_text())
            safety = self.create_snapshot(
                f"Перед откатом {from_v} → {snap.version}", include_db=restore_db
            )
            log = [f"Создан страховочный снимок {safety.id}"]
            log += self._restore_from_snapshot(Path(snap.path), restore_config, restore_db)
            ok = True
            if run_health_check:
                ok, out = self.health_check()
                log.append(f"Проверка после отката: {out}")
            to_v = self.current_version()
            res = OperationResult(
                ok=ok,
                action="rollback",
                message=(
                    f"Выполнен откат {from_v} → {to_v} (снимок {snap.id})"
                    if ok
                    else f"Откат к {to_v} выполнен, но проверка работоспособности не пройдена. "
                    f"Можно вернуться к страховочному снимку {safety.id}"
                ),
                from_version=from_v,
                to_version=to_v,
                snapshot_id=safety.id,
                restart_required=True,
                deps_changed=dependencies_from_pyproject(self._pyproject_text())
                != pyproject_before,
                log=log,
            )
            self._log_result(res)
            return res


# ---------------------------------------------------------------- CLI (в т.ч. аварийный)


def configure_stdio() -> None:
    """Вывод в перенаправленный поток (файл, cp1251-консоль) не должен падать на символах ✔/✖."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")


def _human_size(n: float) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if n < 1024 or unit == "ГБ":
            return f"{n:.0f} {unit}" if unit == "Б" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} ГБ"


def _print_result(res: OperationResult) -> int:
    print(("✔ " if res.ok else "✖ ") + res.message)
    for line in res.log:
        print("  ·", line)
    if res.deps_changed:
        print("  ! Изменились зависимости: выполните  python -m pip install -e .")
    if res.restart_required:
        print("  ! Перезапустите интерфейс и API, чтобы загрузить новую версию.")
    return 0 if res.ok else 1


def add_version_commands(sub: argparse._SubParsersAction) -> None:
    sub.add_parser("version", help="Текущая версия")
    sub.add_parser("list", help="Список снимков")
    sub.add_parser("history", help="Журнал операций")
    p = sub.add_parser("snapshot", help="Создать снимок текущей версии")
    p.add_argument("--label", default="Ручной снимок")
    p.add_argument("--no-db", action="store_true", help="Не включать копию базы данных")
    p = sub.add_parser("build", help="Собрать пакет обновления из текущего кода")
    p.add_argument("--out", default=None)
    p.add_argument("--notes", default="")
    p = sub.add_parser("inspect", help="Проверить пакет обновления")
    p.add_argument("package")
    p = sub.add_parser("update", help="Установить пакет обновления")
    p.add_argument("package")
    p.add_argument("--allow-downgrade", action="store_true")
    p.add_argument("--skip-check", action="store_true", help="Не проверять импорт после замены")
    p = sub.add_parser("rollback", help="Откатиться к снимку")
    p.add_argument("snapshot_id")
    p.add_argument("--config", action="store_true", help="Восстановить и конфигурацию")
    p.add_argument("--restore-db", action="store_true", help="Восстановить и базу данных")
    p.add_argument("--skip-check", action="store_true")


def run_version_command(args: argparse.Namespace, vm: VersionManager) -> int:
    try:
        if args.cmd == "version":
            print(vm.current_version())
        elif args.cmd == "list":
            snaps = vm.list_snapshots()
            if not snaps:
                print("Снимков нет")
            for s in snaps:
                extra = ", ".join(
                    x for x, on in (("конфиг", s.includes_config), ("БД", s.includes_db)) if on
                )
                print(f"{s.id:<32} v{s.version:<8} {_human_size(s.size):>9}  [{extra}]  {s.label}")
        elif args.cmd == "history":
            for h in vm.history():
                print(json.dumps(h, ensure_ascii=False))
        elif args.cmd == "snapshot":
            s = vm.create_snapshot(args.label, include_db=not args.no_db)
            print(f"Снимок создан: {s.id} ({_human_size(s.size)}) → {s.path}")
        elif args.cmd == "build":
            print(f"Пакет обновления: {vm.build_update_package(args.out, args.notes)}")
        elif args.cmd == "inspect":
            info = vm.inspect_package(args.package)
            print(
                f"Пакет: {info.version} (установлена {info.current_version}), файлов {info.files}"
            )
            for e in info.errors:
                print("  ✖", e)
            for w in info.warnings:
                print("  !", w)
            return 0 if info.ok else 1
        elif args.cmd == "update":
            return _print_result(
                vm.apply_update(args.package, args.allow_downgrade, not args.skip_check)
            )
        elif args.cmd == "rollback":
            return _print_result(
                vm.rollback(args.snapshot_id, args.config, args.restore_db, not args.skip_check)
            )
        else:
            return 2
    except AdminError as exc:
        print(f"✖ {exc}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="szm_recovery", description="Версии программы: снимки, обновление, откат"
    )
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--db", default=None, help="Путь к SQLite (по умолчанию data/szm.db)")
    add_version_commands(ap.add_subparsers(dest="cmd", required=True))
    args = ap.parse_args(argv)
    configure_stdio()
    return run_version_command(args, VersionManager(args.root, db_path=args.db))


if __name__ == "__main__":
    raise SystemExit(main())
