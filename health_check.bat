@echo off
setlocal
cd /d "%~dp0"
echo Checking Local High-Accuracy RAG health...

if not exist ".venv\Scripts\python.exe" goto :ps_fallback
".venv\Scripts\python.exe" scripts\check_health.py --wait-seconds 0
exit /b %errorlevel%

:ps_fallback
powershell -NoProfile -Command "try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 5; $r | ConvertTo-Json -Depth 4 } catch { Write-Error $_; exit 1 }"
endlocal
