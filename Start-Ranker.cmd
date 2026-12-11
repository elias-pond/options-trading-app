@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Double-click Setup-Ranker.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -E -s -c "from zoneinfo import ZoneInfo; ZoneInfo('America/New_York')" >nul 2>nul
if errorlevel 1 (
    echo The Eastern time zone data is missing. Double-click Setup-Ranker.cmd to repair it.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -E -s -m ranker_server --open
if errorlevel 1 pause
