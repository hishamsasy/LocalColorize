@echo off
title Local Photo Colorizer
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found.
    echo Run: python -m venv .venv ^& .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting Local Photo Colorizer...
echo Browser will open automatically.
echo Close this window to stop the server.
echo.

.venv\Scripts\python app.py
pause
