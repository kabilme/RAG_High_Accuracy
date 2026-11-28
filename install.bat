@echo off
setlocal
cd /d "%~dp0"
echo === Local High-Accuracy RAG Installer ===

where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3 is not installed or not on PATH.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 exit /b 1
)

echo Running hardware-aware setup...
".venv\Scripts\python.exe" scripts\setup.py
if errorlevel 1 (
    echo Setup encountered an error.
    exit /b 1
)

echo.
echo Installation complete. To acquire local models, run:
echo   .venv\Scripts\python.exe scripts\download_models.py
echo Then launch the application with start.bat
endlocal

