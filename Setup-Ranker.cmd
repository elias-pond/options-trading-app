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
".venv\Scripts\python.exe" -m pip install -r requirements-v2.txt
if errorlevel 1 (
    echo Setup did not finish. Check your internet connection and try again.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements-ranker.txt
if errorlevel 1 (
    echo Demo is ready. The moomoo SDK could not be installed for live quotes.
    echo Double-click Start-Ranker.cmd. To retry SDK setup, run this script again.
    pause
    exit /b 0
)
echo Setup complete. Double-click Start-Ranker.cmd.
pause
