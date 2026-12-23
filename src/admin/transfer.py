"""Архив переноса системы на другую машину и проверка установки после переноса.

Архив — обычный ZIP с деревом проекта (выбранные компоненты) и ``TRANSFER_MANIFEST.json``
(версия, компоненты, SHA-256 каждого файла, версии пакетов, сведения о биометрии).
Если в архив входят биометрические данные, он по умолчанию шифруется паролем
(AES-256-GCM, см. ``transfer_crypto``). Виртуальное окружение, ``.env`` и ключи в архив
не попадают никогда: окружение не переносимо между машинами, а секреты передаются отдельно.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from src.admin import transfer_crypto
from src.admin.auth import AUTH_FILE, AdminAuth
from src.admin.transfer_crypto import TRANSFER_MANIFEST, TransferError
from src.admin.versioning import (
    CONFIG_PATHS,
    MANAGED_PATHS,
    iter_tree,
    now_utc,
    read_version,
    sha256_file,
    sqlite_backup,
)

TOOL_NAME = "szm_transfer_tool.py"
README_NAME = "ПЕРЕНОС_README.txt"
# уже сжатые форматы кладутся без повторного сжатия — быстрее и не раздувает архив
_STORED_SUFFIXES = {".mp4", ".avi", ".mkv", ".pt", ".onnx", ".jpg", ".jpeg", ".png", ".zip", ".gz"}


@dataclass(frozen=True)
class Component:
    key: str
    title: str
    paths: tuple[str, ...]
    biometric: bool = False
    default: bool = True
    required: bool = False


COMPONENTS: dict[str, Component] = {
    c.key: c
    for c in (
        Component(
            "code", "Программа: код, скрипты, тесты, документация", MANAGED_PATHS, required=True
        ),
        Component(
            "config",
            "Конфигурация (config/): настройки, резервная копия зон и камер; пароль администратора (хэш)",
            (*CONFIG_PATHS, f"data/admin/{AUTH_FILE}"),
        ),
        Component("models", "Веса нейросетей (models/)", ("models",)),
        Component(
            "database",
            "База данных: сотрудники, шаблоны лиц, справочники (зоны, камеры, допуски), журнал событий",
            (),
            biometric=True,
        ),
        Component("faces", "Фотографии сотрудников (data/faces/)", ("data/faces",), biometric=True),
        # персональные данные — как и биометрия, только в зашифрованном архиве
        Component(
            "consents",
            "Сканы согласий сотрудников на обработку биометрии (data/consents/)",
            ("data/consents",),
            biometric=True,
        ),
        Component(
            "media",
            "Видео и разметка (data/videos, data/annotations)",
            ("data/videos", "data/annotations"),
            default=False,
        ),
        Component(
            "outputs",
            "Результаты обработки и экспериментов (outputs/)",
            ("outputs",),
            default=False,
        ),
        Component(
            "snapshots",
            "Снимки версий для отката (data/admin/snapshots, содержат копии БД)",
            ("data/admin/snapshots",),
            biometric=True,
            default=False,
        ),
    )
}


@dataclass
class TransferResult:
    path: Path
    tool_path: Path
    size: int
    files: int
    encrypted: bool
    components: list[str]
    warnings: list[str] = field(default_factory=list)


def _db_rel(root: Path, db_path: Path) -> str:
    with contextlib.suppress(ValueError):
        return db_path.resolve().relative_to(root.resolve()).as_posix()
    return "data/szm.db"


def component_files(root: Path, key: str, db_path: Path | None = None) -> list[str]:
    comp = COMPONENTS[key]
    if key == "database":
        return [_db_rel(root, db_path)] if db_path and db_path.is_file() else []
    files = [f for f in iter_tree(root, comp.paths) if not f.endswith("/.lock")]
    if key == "code":
        files = [f for f in files if PurePosixPath(f).name != ".env"]
    return files


def estimate(root: Path, components: Iterable[str], db_path: Path | None = None) -> dict:
    """Число файлов и объём по компонентам — для предпросмотра в интерфейсе."""
    out = {}
    for key in components:
        files = component_files(root, key, db_path)
        size = 0
        for rel in files:
            p = db_path if key == "database" and db_path else root / rel
            with contextlib.suppress(OSError):
                size += p.stat().st_size
        out[key] = {"files": len(files), "bytes": size}
    return out


def _template_stats(db_file: Path) -> dict:
    with contextlib.closing(sqlite3.connect(str(db_file))) as con:
        try:
            total, enc = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(encrypted), 0) FROM face_templates"
            ).fetchone()
            employees = con.execute("SELECT COUNT(*) FROM employees").fetchone()[0]
            events = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        except sqlite3.DatabaseError:
            return {"templates": 0, "templates_encrypted": 0, "employees": 0, "events": 0}
    return {
        "templates": int(total),
        "templates_encrypted": int(enc),
        "employees": int(employees),
        "events": int(events),
    }


def key_fingerprint(env_name: str = "SZM_FERNET_KEY") -> str | None:
    """Отпечаток ключа шифрования шаблонов: позволяет сверить ключ, не раскрывая его."""
    key = os.environ.get(env_name)
    return hashlib.sha256(key.encode()).hexdigest()[:16] if key else None


def _packages() -> list[str]:
    seen = {}
    for d in importlib.metadata.distributions():
        name = d.metadata.get("Name")
        if name:
            seen[name.lower()] = f"{name}=={d.version}"
    return sorted(seen.values(), key=str.lower)


def _readme(manifest: dict) -> str:
    v = manifest["version"]
    lines = [
        f"Архив переноса Smart Zone Monitoring, версия {v}, создан {manifest['created_at']}.",
        "",
        "Подробная инструкция: docs/migration_guide.md (внутри архива).",
        "",
        "Кратко (Windows, без Docker):",
        "  1. Установите Python 3.10–3.12 (64-bit).",
        "  2. python szm_transfer_tool.py unpack <архив> --dest C:\\SZM",
        "  3. cd C:\\SZM ; powershell -ExecutionPolicy Bypass -File scripts\\install_windows.ps1",
        "  4. Скопируйте .env со старой машины (ключ SZM_FERNET_KEY и SZM_ADMIN_PASSWORD, если заданы).",
        "  5. .venv\\Scripts\\python -m src.main admin verify-transfer",
        "  6. .venv\\Scripts\\python -m src.main ui",
        "",
        "Linux: scripts/install_linux.sh; Docker: docker compose up --build.",
    ]
    if manifest.get("contains_biometrics"):
        lines += [
            "",
            "ВНИМАНИЕ: архив содержит биометрические персональные данные.",
            "Передавайте его только по защищённому каналу, пароль — отдельно от архива.",
            "После успешного переноса удалите архив и временные копии.",
        ]
    return "\n".join(lines) + "\n"


def export_transfer(
    root: Path | str,
    components: Iterable[str],
    out_dir: Path | str,
    password: str | None = None,
    db_path: Path | str | None = None,
    allow_unencrypted_biometrics: bool = False,
    key_env: str = "SZM_FERNET_KEY",
    notes: str = "",
    progress: Callable[[float, str], None] | None = None,
) -> TransferResult:
    root = Path(root).resolve()
    db = Path(db_path) if db_path else None
    keys = ["code", *[k for k in components if k != "code"]]
    unknown = [k for k in keys if k not in COMPONENTS]
    if unknown:
        raise TransferError(f"Неизвестные компоненты: {unknown}")
    biometric = [k for k in keys if COMPONENTS[k].biometric]
    if biometric and not password and not allow_unencrypted_biometrics:
        raise TransferError(
            "Архив содержит биометрические данные — задайте пароль шифрования "
            "(или явно подтвердите перенос без шифрования)"
        )
    if password:
        transfer_crypto.check_password(password)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    version = read_version(root)
    stamp = f"{now_utc():%Y%m%d-%H%M%S}"
    zip_path = out / f"szm-transfer-{version}-{stamp}.zip"
    final_path = zip_path.with_name(zip_path.name + ".enc") if password else zip_path
    partial = zip_path.with_name(zip_path.name + ".partial")

    plan: list[tuple[str, Path]] = []
    for key in keys:
        for rel in component_files(root, key, db):
            if key != "database":
                plan.append((rel, root / rel))
    warnings: list[str] = []
    stats: dict = {}
    files_meta: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as td:
        if "database" in keys:
            if db and db.is_file():
                db_copy = Path(td) / "szm.db"
                sqlite_backup(db, db_copy)
                stats = _template_stats(db_copy)
                plan.append((_db_rel(root, db), db_copy))
            else:
                warnings.append("База данных не найдена — компонент пропущен")
        try:
            total = len(plan) or 1
            with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
                for i, (rel, src) in enumerate(plan):
                    comp = (
                        zipfile.ZIP_STORED
                        if PurePosixPath(rel).suffix.lower() in _STORED_SUFFIXES
                        else zipfile.ZIP_DEFLATED
                    )
                    zf.write(src, rel, compress_type=comp)
                    files_meta[rel] = {"sha256": sha256_file(src), "size": src.stat().st_size}
                    if progress and i % 20 == 0:
                        progress(0.85 * i / total, rel)
                manifest = {
                    "kind": "szm-transfer",
                    "format": 1,
                    "version": version,
                    "created_at": now_utc().isoformat(timespec="seconds"),
                    "notes": notes,
                    "components": keys,
                    "contains_biometrics": bool(biometric),
                    "encrypted_archive": bool(password),
                    **stats,
                    "key_fingerprint": (
                        key_fingerprint(key_env) if stats.get("templates_encrypted") else None
                    ),
                    "source": {
                        "python": platform.python_version(),
                        "platform": platform.platform(),
                        "machine": platform.machine(),
                    },
                    "packages": _packages(),
                    "files": files_meta,
                }
                zf.writestr(TRANSFER_MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=1))
                zf.writestr(README_NAME, _readme(manifest))
            if password:
                if progress:
                    progress(0.9, "шифрование архива")
                transfer_crypto.encrypt_file(partial, final_path, password)
                partial.unlink()
            else:
                partial.replace(final_path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    tool = out / TOOL_NAME
    shutil.copyfile(Path(transfer_crypto.__file__), tool)
    if stats.get("templates_encrypted"):
        warnings.append(
            "Шаблоны лиц зашифрованы ключом SZM_FERNET_KEY — перенесите ключ отдельно от архива "
            f"(отпечаток {manifest['key_fingerprint']})"
        )
    if progress:
        progress(1.0, "готово")
    return TransferResult(
        path=final_path,
        tool_path=tool,
        size=final_path.stat().st_size,
        files=len(files_meta),
        encrypted=bool(password),
        components=keys,
        warnings=warnings,
    )


def list_transfers(out_dir: Path | str) -> list[Path]:
    d = Path(out_dir)
    if not d.is_dir():
        return []
    return sorted(
        (
            p
            for p in d.iterdir()
            if p.name.startswith("szm-transfer-") and p.suffix in {".zip", ".enc"}
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def verify_installation(root: Path | str, settings=None) -> dict:  # noqa: ANN001
    """Проверка установки после переноса: целостность файлов, модели, БД, ключ, Python."""
    from src.core.settings import database_url, load_settings, resolve_path

    root = Path(root)
    s = settings or load_settings()
    checks: list[dict] = []

    def add(name: str, ok: bool | None, detail: str) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    manifest: dict = {}
    if (root / TRANSFER_MANIFEST).is_file():
        rep = transfer_crypto.verify_tree(root)
        manifest = rep["manifest"]
        add(
            "Целостность файлов",
            rep["ok"],
            f"проверено {rep['checked']}, отсутствует {len(rep['missing'])}, "
            f"изменено {len(rep['mismatched'])}"
            + (f" (напр. {(rep['missing'] + rep['mismatched'])[0]})" if not rep["ok"] else ""),
        )
        cur = read_version(root)
        add(
            "Версия программы",
            cur == manifest.get("version"),
            f"установлена {cur}, в архиве {manifest.get('version')}",
        )
    else:
        add(
            "Целостность файлов", None, f"нет {TRANSFER_MANIFEST} — установка не из архива переноса"
        )

    py = sys.version_info
    add("Python", py >= (3, 10), f"{platform.python_version()} (нужен ≥ 3.10)")
    src_py = (manifest.get("source") or {}).get("python")
    if src_py and src_py.rsplit(".", 1)[0] != f"{py.major}.{py.minor}":
        add("Python как на исходной машине", None, f"было {src_py} — допустимо, но проверьте тесты")

    for label, path in (
        ("Модель детекции людей", s.detection.model),
        ("Модель позы (щиколотки)", s.detection.pose_model),
        ("Детектор лиц YuNet", s.recognition.face_detector_model),
    ):
        p = resolve_path(path)
        add(label, bool(p and p.is_file()), str(path))
    model_cfg = s.recognition.models.get(s.recognition.model)
    if model_cfg and model_cfg.path:
        p = resolve_path(model_cfg.path)
        add(
            f"Модель распознавания ({s.recognition.model})",
            bool(p and p.is_file()),
            model_cfg.path,
        )

    url = database_url(s)
    db_file = Path(url[len("sqlite:///") :]) if url.startswith("sqlite:///") else None
    if db_file and db_file.is_file():
        st = _template_stats(db_file)
        add(
            "База данных",
            True,
            f"сотрудников {st['employees']}, шаблонов {st['templates']}, событий {st['events']}",
        )
        if st["templates_encrypted"]:
            fp = key_fingerprint(s.storage.encryption_key_env)
            expected = manifest.get("key_fingerprint")
            if not fp:
                add(
                    "Ключ шифрования шаблонов",
                    False,
                    "SZM_FERNET_KEY не задан — шаблоны не прочитать",
                )
            elif expected and fp != expected:
                add("Ключ шифрования шаблонов", False, "ключ не совпадает с ключом исходной машины")
            else:
                add("Ключ шифрования шаблонов", True, f"отпечаток {fp}")
    else:
        add("База данных", None, "файла БД нет — будет создана пустая при первом запуске")

    admin_dir = Path(s.admin.dir) if Path(s.admin.dir).is_absolute() else root / s.admin.dir
    mode = AdminAuth(admin_dir, s.admin.password_env).mode
    add(
        "Пароль администратора",
        True if mode != "open" else None,
        {
            "env": f"задан переменной {s.admin.password_env}",
            "stored": "задан в панели администрирования",
            "open": "не задан — раздел открыт без пароля (можно задать на вкладке «Доступ»)",
        }[mode],
    )
    try:
        import cv2  # noqa: F401
        import onnxruntime  # noqa: F401

        add("Ключевые библиотеки", True, "opencv, onnxruntime импортируются")
    except Exception as exc:  # noqa: BLE001
        add("Ключевые библиотеки", False, str(exc))
    try:  # необязательный пакет (AGPL-3.0): только метод зоны «щиколотки»
        import ultralytics  # noqa: F401

        add("Модель позы (метод «щиколотки»)", True, "пакет ultralytics установлен")
    except Exception:  # noqa: BLE001
        add(
            "Модель позы (метод «щиколотки»)",
            None,
            "пакет ultralytics не установлен — метод недоступен",
        )
    hard_fail = any(c["ok"] is False for c in checks if c["check"] != "Пароль администратора")
    return {"ok": not hard_fail, "checks": checks, "manifest_version": manifest.get("version")}
