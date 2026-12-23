"""Удобный запуск интерфейса: «уже запущено?», открытие браузера, остановка, ярлыки Windows.

Используется командами ``python -m src.main ui | stop | shortcut`` и файлами
«Запустить систему.bat» / «Остановить систему.bat» в корне проекта.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PORT = 8501
STOP_EXIT_CODE = 76  # код выхода интерфейса «остановлен командой stop», супервизор не перезапускает
APP_TITLE = "Контроль опасных зон"
ICON = ROOT / "src" / "ui" / "assets" / "szm.ico"


class LauncherError(RuntimeError):
    pass


def ui_url(port: int = DEFAULT_PORT) -> str:
    return f"http://localhost:{port}"


def is_running(port: int = DEFAULT_PORT, timeout: float = 1.0) -> bool:
    """Отвечает ли на порту интерфейс Streamlit (проверка /_stcore/health)."""
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/_stcore/health", timeout=timeout
        ) as r:
            return r.status == 200 and r.read().strip() == b"ok"
    except OSError:
        return False


def port_busy(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def open_when_ready(port: int, timeout_s: float = 300.0) -> threading.Thread:
    """Фоновое ожидание готовности интерфейса и открытие браузера (один раз)."""

    def _wait() -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if is_running(port):
                print(f"Система готова: {ui_url(port)} — открываю браузер.", flush=True)
                webbrowser.open(ui_url(port))
                return
            time.sleep(1.0)

    t = threading.Thread(target=_wait, name="open-browser", daemon=True)
    t.start()
    return t


def set_console_title(title: str) -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleTitleW(title)
        except (AttributeError, OSError):
            pass


def _cmdline(proc) -> str:
    import psutil

    try:
        return " ".join(proc.cmdline())
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        return ""


def find_ui_process(port: int = DEFAULT_PORT):
    """Процесс Streamlit этой системы, слушающий порт, или None. Чужую программу не трогаем."""
    import psutil

    pid = None
    for c in psutil.net_connections(kind="tcp"):
        if c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN and c.pid:
            pid = c.pid
            break
    if pid is None:
        return None
    proc = psutil.Process(pid)
    cmd = _cmdline(proc)
    if "streamlit" not in cmd or "app.py" not in cmd:
        raise LauncherError(
            f"Порт {port} занят другой программой ({proc.name()}), её не останавливаю."
        )
    return proc


def stop(port: int = DEFAULT_PORT) -> bool:
    """Останавливает интерфейс на порту. False — система не была запущена."""
    import psutil

    proc = find_ui_process(port)
    if proc is None:
        return False
    # Над Streamlit — супервизор `src.main ui`; в .venv Windows каждый python.exe ещё и обёртка,
    # передающая код выхода дальше. Ждём всю цепочку до верхнего супервизора.
    chain = []
    for p in proc.parents():
        cmd = _cmdline(p)
        if "src.main" not in cmd and "streamlit" not in cmd:
            break
        chain.append(p)
    if sys.platform == "win32":
        # TerminateProcess с заданным кодом: супервизор увидит STOP_EXIT_CODE и завершится сам.
        os.kill(proc.pid, STOP_EXIT_CODE)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except psutil.TimeoutExpired:
        proc.kill()
    for p in chain:
        try:
            p.wait(timeout=10)
        except psutil.TimeoutExpired:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    return True


def is_stop_code(code: int) -> bool:
    return code == STOP_EXIT_CODE or (sys.platform != "win32" and code == -15)


def desktop_dir() -> Path:
    """Рабочий стол текущего пользователя (с учётом переноса в OneDrive)."""
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(out.stdout.strip())


def _make_lnk(path: Path, target: Path, args: str, description: str) -> None:
    def q(s: str | Path) -> str:  # строка PowerShell в одинарных кавычках
        return "'" + str(s).replace("'", "''") + "'"

    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut(" + q(path) + "); "
        f"$s.TargetPath = {q(target)}; $s.Arguments = {q(args)}; "
        f"$s.WorkingDirectory = {q(ROOT)}; $s.Description = {q(description)}; "
        f"$s.IconLocation = {q(str(ICON) + ',0')}; $s.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", script], check=True, capture_output=True
    )


def create_shortcuts(desktop: Path | None = None) -> list[Path]:
    """Ярлык запуска на рабочем столе и «Остановить систему» рядом с ним."""
    if sys.platform != "win32":
        raise LauncherError("Ярлыки создаются только в Windows.")
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    if not python.exists():
        python = Path(sys.executable)
    desktop = desktop or desktop_dir()
    start = desktop / f"{APP_TITLE}.lnk"
    stop_lnk = desktop / f"{APP_TITLE} — остановить.lnk"
    # Запуск — прямо python.exe (без .bat): при Ctrl+C cmd не спрашивает «Завершить пакетный файл?»
    _make_lnk(
        start, python, "-m src.main ui --open-browser", f"Запустить «{APP_TITLE}» и открыть браузер"
    )
    _make_lnk(stop_lnk, ROOT / "Остановить систему.bat", "", f"Остановить «{APP_TITLE}»")
    return [start, stop_lnk]
