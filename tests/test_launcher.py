"""Удобный запуск: проверка «уже запущено», остановка, разбор команд."""

import socket
import sys

import pytest

from src import launcher
from src.main import main


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_not_running_on_free_port():
    port = _free_port()
    assert not launcher.is_running(port, timeout=0.3)
    assert not launcher.port_busy(port)
    assert launcher.stop(port) is False


def test_foreign_program_on_port_is_not_stopped():
    with socket.socket() as srv:  # «чужая программа»: слушает порт, но это не Streamlit
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        port = srv.getsockname()[1]
        assert launcher.port_busy(port)
        assert not launcher.is_running(port, timeout=0.3)
        with pytest.raises(launcher.LauncherError, match="другой программой"):
            launcher.stop(port)


def test_ui_refuses_busy_port(capsys):
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        port = srv.getsockname()[1]
        assert main(["ui", "--port", str(port)]) == 1
    assert "занят другой программой" in capsys.readouterr().out


def test_stop_cli_when_not_running(capsys):
    assert main(["stop", "--port", str(_free_port())]) == 0
    assert "не запущена" in capsys.readouterr().out


def test_stop_code_is_not_restart():
    from src.admin.versioning import RESTART_EXIT_CODE

    assert launcher.is_stop_code(launcher.STOP_EXIT_CODE)
    assert not launcher.is_stop_code(RESTART_EXIT_CODE)
    assert not launcher.is_stop_code(0)


@pytest.mark.skipif(sys.platform != "win32", reason="ярлыки — только Windows")
def test_create_shortcuts(tmp_path):
    paths = launcher.create_shortcuts(desktop=tmp_path)
    assert [p.name for p in paths] == [
        "Контроль опасных зон.lnk",
        "Контроль опасных зон — остановить.lnk",
    ]
    assert all(p.exists() for p in paths)


def test_launch_files_exist():
    assert launcher.ICON.exists()
    for name in ("Запустить систему.bat", "Остановить систему.bat"):
        text = (launcher.ROOT / name).read_bytes()
        assert b"\r\n" in text  # cmd.exe нужны переводы строк CRLF
