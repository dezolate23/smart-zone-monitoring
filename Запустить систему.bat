@echo off
chcp 65001 >nul
rem Запуск системы «Контроль опасных зон»: двойной щелчок — система запускается и открывается браузер.
rem Если система уже работает, просто открывается браузер.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Система не установлена: нет папки .venv.
    echo Установка: powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m src.main ui --open-browser %*
if errorlevel 1 pause
