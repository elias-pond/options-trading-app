@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Double-click Setup-Ranker.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m ranker_server --open
if errorlevel 1 pause
