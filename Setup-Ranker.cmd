@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 -m venv .venv
    if exist ".venv\Scripts\python.exe" goto install
)
where python >nul 2>nul
if not errorlevel 1 (
    python -m venv .venv
    if exist ".venv\Scripts\python.exe" goto install
)
if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" (
    "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv
    if exist ".venv\Scripts\python.exe" goto install
)
echo Install Python 3.12 from https://www.python.org/downloads/windows/ and run setup again.
pause
exit /b 1
:install
".venv\Scripts\python.exe" -E -s -m pip install -r requirements-ranker.txt
if errorlevel 1 (
    echo Setup did not finish. Check your internet connection and try again.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -E -s -c "from zoneinfo import ZoneInfo; ZoneInfo('America/New_York')" >nul 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -E -s -m pip install --force-reinstall --no-deps tzdata
)
".venv\Scripts\python.exe" -E -s -c "import exchange_calendars; import ranker_server"
if errorlevel 1 (
    echo Setup could not load the dashboard dependencies. Review the error above and run setup again.
    pause
    exit /b 1
)
echo Setup complete. Double-click Start-Ranker.cmd.
pause
