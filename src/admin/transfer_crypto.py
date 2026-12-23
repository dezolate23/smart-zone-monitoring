"""Шифрование архива переноса, безопасная распаковка и проверка на целевой машине.

Самодостаточный модуль: стандартная библиотека + ``cryptography`` (только для зашифрованных
архивов). При экспорте его копия кладётся рядом с архивом под именем ``szm_transfer_tool.py``,
поэтому на новой машине систему можно распаковать ДО установки зависимостей проекта:

    python szm_transfer_tool.py unpack szm-transfer-0.2.0-....zip.enc --dest C:\\SZM
    python szm_transfer_tool.py verify C:\\SZM

Формат зашифрованного файла (AES-256-GCM, потоково, блоками по 4 МБ):
    MAGIC(8) | salt(16) | iterations(4, BE) | chunk_size(4, BE) | блоки…
    блок = nonce(12) | len(4, BE) | ciphertext+tag
Ключ — PBKDF2-HMAC-SHA256(пароль, salt, iterations). Номер блока и признак последнего блока
входят в AAD: перестановка, удаление или обрезка блоков обнаруживаются при расшифровке.
"""

from __future__ import annotations

import argparse
import contextlib
import getpass
import hashlib
import json
import os
import struct
import sys
import zipfile
from pathlib import Path, PurePosixPath

MAGIC = b"SZMENC01"
SALT_LEN = 16
NONCE_LEN = 12
TAG_LEN = 16
KDF_ITERATIONS = 600_000
CHUNK_SIZE = 4 * 1024 * 1024
TRANSFER_MANIFEST = "TRANSFER_MANIFEST.json"
MIN_PASSWORD_LEN = 12


class TransferError(RuntimeError):
    """Ошибка шифрования/распаковки/проверки (сообщение показывается пользователю)."""


def _require_crypto():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: F401
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise TransferError(
            "Для зашифрованного архива нужен пакет cryptography: python -m pip install cryptography"
        ) from exc


def _derive_key(password: str, salt: bytes, iterations: int) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=iterations)
    return kdf.derive(password.encode("utf-8"))


def _aad(index: int, final: bool) -> bytes:
    return MAGIC + struct.pack(">QB", index, int(final))


def check_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LEN:
        raise TransferError(f"Пароль архива должен быть не короче {MIN_PASSWORD_LEN} символов")


def is_encrypted(path: Path | str) -> bool:
    with open(path, "rb") as fh:
        return fh.read(len(MAGIC)) == MAGIC


def encrypt_file(
    src: Path | str,
    dst: Path | str,
    password: str,
    chunk_size: int = CHUNK_SIZE,
    iterations: int = KDF_ITERATIONS,
) -> None:
    _require_crypto()
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    check_password(password)
    salt = os.urandom(SALT_LEN)
    aes = AESGCM(_derive_key(password, salt, iterations))
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(MAGIC + salt + struct.pack(">II", iterations, chunk_size))
        index, chunk = 0, fi.read(chunk_size)
        while True:
            nxt = fi.read(chunk_size)
            final = not nxt
            nonce = os.urandom(NONCE_LEN)
            ct = aes.encrypt(nonce, chunk, _aad(index, final))
            fo.write(nonce + struct.pack(">I", len(ct)) + ct)
            if final:
                break
            chunk, index = nxt, index + 1


def decrypt_file(src: Path | str, dst: Path | str, password: str) -> None:
    _require_crypto()
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    size = os.path.getsize(src)
    try:
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            if fi.read(len(MAGIC)) != MAGIC:
                raise TransferError("Файл не является зашифрованным архивом переноса")
            salt = fi.read(SALT_LEN)
            iterations, chunk_size = struct.unpack(">II", fi.read(8))
            aes = AESGCM(_derive_key(password, salt, iterations))
            index, done = 0, False
            while not done:
                hdr = fi.read(NONCE_LEN + 4)
                if len(hdr) < NONCE_LEN + 4:
                    raise TransferError("Архив обрезан или повреждён")
                (n,) = struct.unpack(">I", hdr[NONCE_LEN:])
                if n > chunk_size + TAG_LEN:
                    raise TransferError("Архив повреждён (некорректная длина блока)")
                ct = fi.read(n)
                if len(ct) != n:
                    raise TransferError("Архив обрезан или повреждён")
                done = fi.tell() == size
                try:
                    fo.write(aes.decrypt(hdr[:NONCE_LEN], ct, _aad(index, done)))
                except InvalidTag as exc:
                    raise TransferError(
                        "Неверный пароль или архив повреждён"
                        if index == 0
                        else f"Архив повреждён или изменён (блок {index})"
                    ) from exc
                index += 1
    except BaseException:
        Path(dst).unlink(missing_ok=True)
        raise


def _safe_name(name: str) -> bool:
    if not name or "\\" in name or ":" in name:
        return False
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts


def safe_extract(archive: Path | str, dest: Path | str) -> int:
    """Распаковка с защитой от path traversal (абсолютные пути, «..», буквы дисков)."""
    dest = Path(dest)
    with zipfile.ZipFile(archive) as zf:
        bad = [n for n in zf.namelist() if not _safe_name(n)]
        if bad:
            raise TransferError(f"Архив содержит недопустимые пути: {bad[:3]}")
        dest.mkdir(parents=True, exist_ok=True)
        zf.extractall(dest)
        return len(zf.namelist())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_tree(root: Path | str) -> dict:
    """Сверяет распакованные файлы с TRANSFER_MANIFEST.json (наличие и SHA-256)."""
    root = Path(root)
    mpath = root / TRANSFER_MANIFEST
    if not mpath.is_file():
        raise TransferError(
            f"Нет {TRANSFER_MANIFEST} в {root}: это не распакованный архив переноса"
        )
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    missing, mismatched = [], []
    for rel, meta in manifest.get("files", {}).items():
        p = root / rel
        if not p.is_file():
            missing.append(rel)
        elif _sha256(p) != meta["sha256"]:
            mismatched.append(rel)
    return {
        "ok": not missing and not mismatched,
        "checked": len(manifest.get("files", {})),
        "missing": missing,
        "mismatched": mismatched,
        "manifest": manifest,
    }


def unpack(archive: Path | str, dest: Path | str, password: str | None = None) -> dict:
    """(Расшифровка) → распаковка → проверка контрольных сумм."""
    archive, dest = Path(archive), Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise TransferError(f"Каталог {dest} не пуст: распаковывайте в новый пустой каталог")
    tmp = None
    try:
        if is_encrypted(archive):
            if password is None:
                password = getpass.getpass("Пароль архива: ")
            tmp = dest.parent / (dest.name + ".decrypting.zip")
            dest.parent.mkdir(parents=True, exist_ok=True)
            decrypt_file(archive, tmp, password)
            safe_extract(tmp, dest)
        else:
            safe_extract(archive, dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return verify_tree(dest)


def _print_report(rep: dict) -> int:
    m = rep["manifest"]
    print(f"Версия программы: {m.get('version')}; архив создан {m.get('created_at')}")
    print(f"Компоненты: {', '.join(m.get('components', []))}")
    print(f"Проверено файлов: {rep['checked']}")
    for rel in rep["missing"][:20]:
        print("  ✖ отсутствует:", rel)
    for rel in rep["mismatched"][:20]:
        print("  ✖ контрольная сумма не совпадает:", rel)
    if m.get("templates_encrypted"):
        print(
            "  ! Шаблоны лиц зашифрованы: перенесите ключ SZM_FERNET_KEY отдельно "
            f"(отпечаток ключа: {m.get('key_fingerprint')})"
        )
    print("✔ Целостность подтверждена" if rep["ok"] else "✖ Архив распакован с ошибками")
    return 0 if rep["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # cp1251-консоль/файл не должны падать на ✔/✖
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(prog="szm_transfer_tool", description="Перенос системы")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("unpack", help="Расшифровать (если нужно), распаковать и проверить")
    p.add_argument("archive")
    p.add_argument("--dest", required=True, help="Новый пустой каталог установки")
    p = sub.add_parser("decrypt", help="Только расшифровать в .zip")
    p.add_argument("archive")
    p.add_argument("--out", required=True)
    p = sub.add_parser("verify", help="Проверить распакованный каталог по манифесту")
    p.add_argument("root")
    args = ap.parse_args(argv)
    password = os.environ.get("SZM_TRANSFER_PASSWORD")  # для неинтерактивного запуска
    try:
        if args.cmd == "unpack":
            return _print_report(unpack(args.archive, args.dest, password))
        if args.cmd == "decrypt":
            decrypt_file(args.archive, args.out, password or getpass.getpass("Пароль архива: "))
            print(f"✔ Расшифровано: {args.out}")
            return 0
        return _print_report(verify_tree(args.root))
    except TransferError as exc:
        print(f"✖ {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
