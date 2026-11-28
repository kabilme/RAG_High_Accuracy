@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" goto :missing_venv
".venv\Scripts\python.exe" scripts\manage_services.py start
exit /b %errorlevel%

:missing_venv
echo ERROR: .venv not found. Run install.bat first.
exit /b 1
