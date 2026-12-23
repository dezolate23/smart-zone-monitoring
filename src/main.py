"""CLI прототипа.

python -m src.main process --source data/videos/test.mp4 [--tracker botsort] [--zone-method ankles] ...
python -m src.main api      — FastAPI на порту из конфигурации
python -m src.main ui       — Streamlit-интерфейс (с автоперезапуском после обновления);
                              --open-browser — открыть браузер, --port — другой порт
python -m src.main stop     — остановить запущенный интерфейс
python -m src.main shortcut — ярлыки «Контроль опасных зон» на рабочем столе (Windows)
python -m src.main admin …  — версии, обновление, откат, архив переноса (src/admin/cli.py)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import typing
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.services import AppContext  # noqa: E402
from src.core.settings import FaceModelName, load_settings  # noqa: E402
from src.launcher import DEFAULT_PORT  # noqa: E402

logger = logging.getLogger("szm")


def cmd_process(args: argparse.Namespace) -> int:
    ctx = AppContext(load_settings(args.config))
    params = {
        "tracker": args.tracker,
        "zone_method": args.zone_method,
        "recognition_model": args.model,
        "strategy": args.strategy,
        "process_fps": args.process_fps,
        "max_seconds": args.max_seconds,
        "camera_id": args.camera_id,
        "motion_compensation": args.motion_compensation,
    }
    if args.no_biometrics:
        params["recognition_enabled"] = False
    res = ctx.run_pipeline(
        args.source or ctx.settings.video.source, {k: v for k, v in params.items() if v is not None}
    )
    summary = {
        k: res.stats[k]
        for k in (
            "run_id",
            "frames_processed",
            "unique_tracks",
            "events",
            "zone_intrusion_events",
            "zone_enter_events",
            "violations",
            "mean_fps",
            "stage_ms",
        )
    }
    summary["output_video"] = res.output_video
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for ev in res.events:
        print(
            f"{ev['video_position_s']:8.2f} с  зона {ev['zone_id']}  трек {ev['track_id']:>3}  "
            f"{ev['event_type']:<24} {ev['access_status'] or '':<10} {ev['employee_name'] or ''}"
        )
    return 0


def cmd_api(args: argparse.Namespace) -> int:
    import uvicorn

    s = load_settings(args.config)
    uvicorn.run("src.api.main:app", host=s.api.host, port=s.api.port)
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Запускает Streamlit под супервизором: код выхода RESTART_EXIT_CODE = перезапуск
    (кнопка «Перезапустить» в администрировании после обновления или отката),
    STOP_EXIT_CODE = остановка командой ``stop``."""
    from src import launcher
    from src.admin.versioning import RESTART_EXIT_CODE

    port = args.port
    launcher.set_console_title(f"{launcher.APP_TITLE} — не закрывайте окно (порт {port})")
    if launcher.is_running(port):
        print(f"Система уже запущена: {launcher.ui_url(port)}", flush=True)
        if args.open_browser:
            webbrowser.open(launcher.ui_url(port))
        return 0
    if launcher.port_busy(port):
        print(f"Порт {port} занят другой программой. Остановите её или запустите с --port 8502.")
        return 1

    env = {**os.environ, "SZM_SUPERVISED": "1"}
    if args.config:
        env["SZM_CONFIG"] = str(Path(args.config).resolve())
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "src" / "ui" / "app.py")]
    cmd += ["--server.port", str(port)]
    print(
        f"Запуск системы «{launcher.APP_TITLE}»… Адрес: {launcher.ui_url(port)}\n"
        "Не закрывайте это окно: закрытие окна останавливает систему.",
        flush=True,
    )
    if args.open_browser:
        launcher.open_when_ready(port)
    while True:
        try:
            code = subprocess.call(cmd, env=env, cwd=ROOT)  # cwd: подхватить .streamlit/config.toml
        except KeyboardInterrupt:  # Ctrl+C в окне — штатная остановка, без трассировки
            print("Система остановлена.", flush=True)
            return 0
        if launcher.is_stop_code(code):
            print("Система остановлена.", flush=True)
            return 0
        if code != RESTART_EXIT_CODE:
            return code
        print("Перезапуск интерфейса…", flush=True)


def cmd_stop(args: argparse.Namespace) -> int:
    from src import launcher

    try:
        stopped = launcher.stop(args.port)
    except launcher.LauncherError as exc:
        print(exc)
        return 1
    print(
        "Система остановлена." if stopped else f"Система не запущена (порт {args.port} свободен)."
    )
    return 0


def cmd_shortcut(_: argparse.Namespace) -> int:
    from src import launcher

    try:
        paths = launcher.create_shortcuts()
    except (launcher.LauncherError, subprocess.CalledProcessError, OSError) as exc:
        print(f"Не удалось создать ярлыки: {exc}")
        return 1
    for p in paths:
        print(f"Создан ярлык: {p}")
    return 0


def cmd_admin(args: argparse.Namespace) -> int:
    from src.admin.cli import run

    return run(args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="szm", description="Контроль опасных зон (Кейс 3)")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process", help="Обработать видео/поток")
    p.add_argument("--source")
    p.add_argument("--camera-id", type=int)
    p.add_argument("--tracker", choices=["bytetrack", "botsort"])
    p.add_argument("--zone-method", choices=["center", "bottom_center", "area_overlap", "ankles"])
    p.add_argument("--model", choices=typing.get_args(FaceModelName))
    p.add_argument("--strategy", choices=["every_frame", "on_entry", "best_frame"])
    p.add_argument("--process-fps", type=float)
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--no-biometrics", action="store_true", help="Режим без биометрии")
    p.add_argument(
        "--motion-compensation",
        choices=["auto", "on", "off"],
        help="Зоны следуют за движением камеры: auto — по признаку камеры в справочнике "
        "(по умолчанию), on — включить, off — выключить",
    )
    p.set_defaults(func=cmd_process)
    sub.add_parser("api", help="Запустить FastAPI").set_defaults(func=cmd_api)
    ui = sub.add_parser("ui", help="Запустить Streamlit")
    ui.add_argument("--port", type=int, default=DEFAULT_PORT)
    ui.add_argument(
        "--open-browser", action="store_true", help="Открыть браузер, когда система будет готова"
    )
    ui.set_defaults(func=cmd_ui)
    st = sub.add_parser("stop", help="Остановить запущенный интерфейс")
    st.add_argument("--port", type=int, default=DEFAULT_PORT)
    st.set_defaults(func=cmd_stop)
    sub.add_parser("shortcut", help="Создать ярлыки на рабочем столе (Windows)").set_defaults(
        func=cmd_shortcut
    )
    from src.admin.cli import build_parser

    adm = sub.add_parser("admin", help="Версии, обновление, откат, перенос")
    build_parser(adm)
    adm.set_defaults(func=cmd_admin)
    from src.admin import users_cli

    usr = sub.add_parser("users", help="Пользователи интерфейса: вход, роли, пароли")
    users_cli.build_parser(usr)
    usr.set_defaults(func=users_cli.run)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
