@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [Ошибка] Не найдено виртуальное окружение .venv
    echo Создайте его: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)
start "" http://127.0.0.1:5000
".venv\Scripts\python.exe" app.py
pause
