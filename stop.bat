@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" goto :fallback
".venv\Scripts\python.exe" scripts\manage_services.py stop
exit /b %errorlevel%

:fallback
echo .venv not found; attempting PowerShell cleanup...
powershell -NoProfile -Command "try { Get-CimInstance Win32_Process | Where-Object { ($_.CommandLine -match 'backend\.app\.main:app') -or ($_.CommandLine -match 'RAG_High_Accuracy.*vite') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } } catch {}"
endlocal
