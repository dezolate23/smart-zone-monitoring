@echo off
chcp 65001 >nul
rem Остановка системы «Контроль опасных зон», запущенной ярлыком или «Запустить систему.bat».
rem Идущая обработка видео прервётся.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m src.main stop %*
timeout /t 5 >nul 2>&1
