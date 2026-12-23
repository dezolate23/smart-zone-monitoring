"""Администрирование: версии программы (обновление и откат) и архив переноса системы."""

from __future__ import annotations

import os
import threading
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from src import version as running
from src.admin.cli import version_manager
from src.admin.transfer import (
    COMPONENTS,
    TOOL_NAME,
    estimate,
    export_transfer,
    list_transfers,
    verify_installation,
)
from src.admin.transfer_crypto import MIN_PASSWORD_LEN, TransferError
from src.admin.versioning import RESTART_EXIT_CODE, AdminError, VersionManager
from src.core.services import AppContext
from src.core.settings import PROJECT_ROOT, resolve_path
from src.ui.views.common import page_header

IN_DOCKER = Path("/.dockerenv").exists()
SUPERVISED = IN_DOCKER or os.environ.get("SZM_SUPERVISED") == "1"


def _size(n: float) -> str:
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if n < 1024 or unit == "ГБ":
            return f"{n:.0f} {unit}" if unit == "Б" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def _files(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        word = "файл"
    elif 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        word = "файла"
    else:
        word = "файлов"
    return f"{n} {word}"


def _busy_jobs(ctx: AppContext) -> int:
    return sum(1 for j in ctx.jobs.values() if j.status in ("queued", "running"))


def _restart_block(vm: VersionManager) -> None:
    disk = vm.current_version()
    if disk != running.__version__:
        st.warning(
            f"Установлена версия **{disk}**, а работает **{running.__version__}**. "
            "Перезапустите приложение, чтобы загрузить установленную версию."
        )
    if SUPERVISED:
        if st.button(
            "Перезапустить приложение",
            type="primary" if disk != running.__version__ else "secondary",
        ):
            st.info("Перезапуск… страница переподключится автоматически через несколько секунд.")
            threading.Timer(1.5, os._exit, args=(RESTART_EXIT_CODE,)).start()
    else:
        st.caption(
            "Автоперезапуск доступен при запуске через `python -m src.main ui` или в Docker. "
            "Сейчас перезапустите процесс Streamlit вручную (Ctrl+C и повторный запуск)."
        )


def _show_result(res: dict) -> None:
    (st.success if res["ok"] else st.error)(res["message"])
    if res.get("rolled_back"):
        st.info("Изменения отменены автоматически: установлена прежняя версия.")
    if res.get("deps_changed"):
        st.warning("Список зависимостей изменился — установите зависимости кнопкой ниже.")
    with st.expander("Подробный журнал операции"):
        st.code("\n".join(res.get("log", [])) or "—", language=None)


def _tab_update(ctx: AppContext, vm: VersionManager) -> None:
    busy = _busy_jobs(ctx)
    if IN_DOCKER:
        st.info(
            "В Docker код программы находится в образе. Обновление: заменить файлы проекта на "
            "хосте и выполнить `docker compose up --build -d`; откат — сборка из предыдущего "
            "снимка или тега образа. Снимки и архив переноса здесь доступны."
        )
    if busy:
        st.warning(f"Идёт обработка видео ({busy}). Обновление и откат станут доступны после неё.")
    changelog = PROJECT_ROOT / "CHANGELOG.md"
    if changelog.is_file():
        with st.expander("История изменений (CHANGELOG)"):
            st.markdown(changelog.read_text(encoding="utf-8"))

    st.subheader("Установить пакет обновления")
    up = st.file_uploader("Пакет обновления szm-update-*.zip", type=["zip"], key="upd_file")
    if up is not None:
        incoming = vm.admin_dir / "incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        pkg = incoming / Path(up.name).name
        pkg.write_bytes(up.getvalue())
        info = vm.inspect_package(pkg)
        c1, c2, c3 = st.columns(3)
        c1.metric("Версия пакета", info.version)
        c2.metric("Установлена", info.current_version)
        c3.metric("Файлов", info.files)
        if info.notes:
            st.markdown(f"**Описание:** {info.notes}")
        if info.created_at:
            st.caption(f"Пакет собран {info.created_at} · Python {info.requires_python or '—'}")
        for e in info.errors:
            st.error(e)
        for w in info.warnings:
            st.warning(w)
        if info.ok:
            st.success("Пакет прошёл проверку: манифест, пути, контрольные суммы, синтаксис.")
        allow = True
        if info.ok and not info.is_upgrade:
            allow = st.checkbox("Разрешить повторную установку / понижение версии")
        check = st.checkbox("Проверить работоспособность после установки", value=True)
        if st.button(
            "Установить обновление",
            type="primary",
            disabled=not info.ok or not allow or bool(busy) or IN_DOCKER,
        ):
            with st.spinner("Снимок текущей версии, замена файлов, проверка…"):
                try:
                    res = vm.apply_update(
                        pkg, allow_downgrade=not info.is_upgrade, run_health_check=check
                    )
                    st.session_state.admin_last = asdict(res)
                except AdminError as exc:
                    st.session_state.admin_last = {"ok": False, "message": str(exc), "log": []}
    last = st.session_state.get("admin_last")
    if last:
        _show_result(last)
        if last.get("deps_changed") and st.button("Установить зависимости (pip install -e .)"):
            with st.spinner("pip install… это может занять несколько минут"):
                ok, out = vm.install_dependencies()
            (st.success if ok else st.error)(
                "Зависимости установлены" if ok else "Ошибка установки зависимостей"
            )
            st.code(out[-3000:], language=None)

    with st.expander("Для разработчика: собрать пакет обновления из текущего кода"):
        st.caption(
            "Пакет содержит код, скрипты, тесты и документацию с контрольными суммами. "
            "Перед сборкой увеличьте номер версии в `src/version.py` и допишите CHANGELOG.md."
        )
        notes = st.text_input("Краткое описание выпуска", key="build_notes")
        if st.button("Собрать пакет"):
            path = vm.build_update_package(notes=notes)
            st.session_state.admin_built = str(path)
        built = st.session_state.get("admin_built")
        if built and Path(built).is_file():
            st.success(f"Пакет собран: `{built}`")
            with open(built, "rb") as fh:
                st.download_button("Скачать пакет", fh, file_name=Path(built).name)


def _tab_rollback(ctx: AppContext, vm: VersionManager) -> None:
    busy = _busy_jobs(ctx)
    st.subheader("Снимки версий")
    st.caption(
        "Снимок создаётся автоматически перед каждым обновлением и откатом. Он содержит код "
        "программы, конфигурацию и согласованную копию базы данных."
    )
    with st.form("snap_form"):
        c1, c2 = st.columns([3, 1])
        label = c1.text_input("Комментарий к снимку", value="Ручной снимок")
        with_db = c2.checkbox("С базой данных", value=True)
        if st.form_submit_button("Создать снимок сейчас"):
            s = vm.create_snapshot(label, include_db=with_db)
            st.success(f"Снимок {s.id} создан ({_size(s.size)})")
    snaps = vm.list_snapshots()
    if not snaps:
        st.info("Снимков пока нет.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Снимок": s.id,
                    "Версия": s.version,
                    "Создан (UTC)": s.created_at.replace("T", " ")[:19],
                    "Комментарий": s.label,
                    "Размер": _size(s.size),
                    "Конфигурация": "да" if s.includes_config else "—",
                    "БД": "да" if s.includes_db else "—",
                }
                for s in snaps
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Откат к снимку")
    ids = [s.id for s in snaps]
    sid = st.selectbox(
        "Снимок",
        ids,
        format_func=lambda i: next(
            f"{s.id} · v{s.version} · {s.label}" for s in snaps if s.id == i
        ),
    )
    snap = next(s for s in snaps if s.id == sid)
    restore_cfg = st.checkbox(
        "Восстановить также конфигурацию (config/)",
        help="Зоны, камеры и допуски с версии 0.5.0 хранятся в базе данных — они возвращаются "
        "вместе с базой данных.",
    )
    restore_db = st.checkbox(
        "Восстановить также базу данных",
        disabled=not snap.includes_db,
        help="Сотрудники, шаблоны и события, появившиеся после снимка, будут потеряны "
        "(текущая БД попадёт в страховочный снимок).",
    )
    confirm = st.checkbox(f"Подтверждаю откат к версии {snap.version}")
    c1, c2 = st.columns(2)
    if c1.button("Откатиться", type="primary", disabled=not confirm or bool(busy)):
        with st.spinner("Страховочный снимок, восстановление, проверка…"):
            try:
                res = vm.rollback(sid, restore_config=restore_cfg, restore_db=restore_db)
                st.session_state.admin_last_rb = asdict(res)
            except AdminError as exc:
                st.session_state.admin_last_rb = {"ok": False, "message": str(exc), "log": []}
    if c2.button("Удалить снимок"):
        vm.delete_snapshot(sid)
        st.rerun()
    if st.session_state.get("admin_last_rb"):
        _show_result(st.session_state.admin_last_rb)
    with st.expander("Аварийный откат, если интерфейс не запускается"):
        st.code(
            "python data/admin/szm_recovery.py list\n"
            "python data/admin/szm_recovery.py rollback <снимок> [--config] [--restore-db]",
            language="bash",
        )
        st.caption(
            "Скрипт — копия модуля версий без зависимостей от кода программы; обновляется при "
            "каждом снимке."
        )


def _tab_transfer(ctx: AppContext, vm: VersionManager) -> None:
    out_dir = resolve_path(ctx.settings.admin.transfer_dir)
    st.subheader("Создать архив для переноса системы")
    st.caption(
        "Архив содержит выбранные компоненты, манифест с контрольными суммами и версиями пакетов, "
        "краткую инструкцию. Виртуальное окружение, `.env` и ключи в архив не включаются."
    )
    sizes = estimate(PROJECT_ROOT, COMPONENTS, vm.db_path)
    chosen = []
    for key, comp in COMPONENTS.items():
        sz = sizes[key]
        label = f"{comp.title} — {_files(sz['files'])}, {_size(sz['bytes'])}"
        if comp.biometric:
            label += " · 🔒 биометрия"
        if st.checkbox(
            label, value=comp.default or comp.required, disabled=comp.required, key=f"tr_{key}"
        ):
            chosen.append(key)
    biometric = [k for k in chosen if COMPONENTS[k].biometric]
    total = sum(sizes[k]["bytes"] for k in chosen)
    st.markdown(f"**Ориентировочный объём до сжатия:** {_size(total)}")
    encrypt = True
    if biometric:
        st.warning(
            "Архив будет содержать биометрические персональные данные: он обязательно шифруется "
            "паролем (AES-256-GCM). Передавайте пароль отдельно от архива."
        )
    else:
        encrypt = st.checkbox("Зашифровать архив паролем", value=False)
    # форма: пароли и комментарий уходят на сервер вместе с нажатием кнопки
    with st.form("transfer_form"):
        pw = pw2 = ""
        if encrypt:
            c1, c2 = st.columns(2)
            pw = c1.text_input(
                f"Пароль архива (не короче {MIN_PASSWORD_LEN} символов)", type="password"
            )
            pw2 = c2.text_input("Повторите пароль", type="password")
        notes = st.text_input("Комментарий (куда и зачем переносится)")
        submitted = st.form_submit_button("Создать архив", type="primary")
    problems = []
    if encrypt and len(pw) < MIN_PASSWORD_LEN:
        problems.append(f"пароль короче {MIN_PASSWORD_LEN} символов")
    if encrypt and pw != pw2:
        problems.append("пароли не совпадают")
    if submitted and problems:
        st.error("Архив не создан: " + "; ".join(problems))
    elif submitted:
        bar = st.progress(0.0, text="Подготовка…")
        try:
            res = export_transfer(
                PROJECT_ROOT,
                chosen,
                out_dir,
                password=pw if encrypt else None,
                db_path=vm.db_path,
                key_env=ctx.settings.storage.encryption_key_env,
                notes=notes,
                progress=lambda f, msg: bar.progress(min(1.0, f), text=msg[-80:]),
            )
            st.session_state.admin_transfer = {
                "path": str(res.path),
                "tool": str(res.tool_path),
                "size": res.size,
                "files": res.files,
                "encrypted": res.encrypted,
                "warnings": res.warnings,
            }
        except (TransferError, OSError) as exc:
            st.error(f"Архив не создан: {exc}")
    tr = st.session_state.get("admin_transfer")
    if tr and Path(tr["path"]).is_file():
        st.success(
            f"Архив создан: `{tr['path']}` — {_size(tr['size'])}, файлов {tr['files']}, "
            + ("зашифрован" if tr["encrypted"] else "без шифрования")
        )
        for w in tr["warnings"]:
            st.warning(w)
        c1, c2 = st.columns(2)
        if tr["size"] <= ctx.settings.admin.max_download_mb * 2**20:
            with open(tr["path"], "rb") as fh:
                c1.download_button("Скачать архив", fh, file_name=Path(tr["path"]).name)
        else:
            c1.info("Архив крупный — скопируйте файл с диска по указанному пути.")
        with open(tr["tool"], "rb") as fh:
            c2.download_button(f"Скачать {TOOL_NAME}", fh, file_name=TOOL_NAME)
        st.caption(
            "На новой машине: `python szm_transfer_tool.py unpack <архив> --dest <пустой каталог>`, "
            "затем `scripts/install_windows.ps1` (или `install_linux.sh`). Подробно — "
            "docs/migration_guide.md."
        )

    archives = list_transfers(out_dir)
    if archives:
        st.subheader("Созданные архивы")
        st.caption("После успешного переноса удалите архивы с биометрическими данными.")
        for p in archives:
            c1, c2 = st.columns([5, 1])
            c1.write(f"`{p.name}` — {_size(p.stat().st_size)}")
            if c2.button("Удалить", key=f"del_{p.name}"):
                p.unlink(missing_ok=True)
                st.session_state.pop("admin_transfer", None)
                st.rerun()

    st.subheader("Проверка установки после переноса")
    if st.button("Проверить эту установку"):
        rep = verify_installation(PROJECT_ROOT, ctx.settings)
        mark = {True: "✅", False: "❌", None: "➖"}
        st.dataframe(
            pd.DataFrame(
                [
                    {"": mark[c["ok"]], "Проверка": c["check"], "Результат": c["detail"]}
                    for c in rep["checks"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        (st.success if rep["ok"] else st.error)(
            "Установка готова к работе" if rep["ok"] else "Есть ошибки — см. таблицу"
        )


def _tab_history(vm: VersionManager) -> None:
    rows = vm.history()
    if not rows:
        st.info("Операций ещё не было.")
        return
    action_ru = {
        "update": "Обновление",
        "rollback": "Откат",
        "snapshot": "Снимок",
        "delete_snapshot": "Удаление снимка",
        "install_dependencies": "Установка зависимостей",
    }
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Время (UTC)": r.get("time", "").replace("T", " ")[:19],
                    "Операция": action_ru.get(r.get("action"), r.get("action")),
                    "Успех": "да" if r.get("ok") else "нет",
                    "Описание": r.get("message") or r.get("label") or "",
                    "Снимок": r.get("snapshot_id") or "",
                }
                for r in rows
            ]
        ),
        hide_index=True,
        width="stretch",
    )


def render(ctx: AppContext) -> None:
    page_header(
        "Администрирование",
        "Установка новой версии, возврат к предыдущей и архив для переноса на другой компьютер. "
        "Раздел доступен администратору после входа в систему — отдельного пароля нет.",
    )
    vm = version_manager(ctx.settings)
    snaps = vm.list_snapshots()
    c1, c2, c3 = st.columns(3)
    c1.metric("Установленная версия", vm.current_version())
    c2.metric("Работающая версия", running.__version__)
    c3.metric("Снимков для отката", len(snaps))
    st.caption(
        f"Режим: {'Docker' if IN_DOCKER else 'локальная установка'} · каталог `{PROJECT_ROOT}`"
    )
    _restart_block(vm)
    t1, t2, t3, t4 = st.tabs(
        [
            ":material/system_update: Обновление",
            ":material/history: Откат",
            ":material/move_up: Перенос системы",
            ":material/receipt_long: Журнал операций",
        ]
    )
    with t1:
        _tab_update(ctx, vm)
    with t2:
        _tab_rollback(ctx, vm)
    with t3:
        _tab_transfer(ctx, vm)
    with t4:
        _tab_history(vm)
