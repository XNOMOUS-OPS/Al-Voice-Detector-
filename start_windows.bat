@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment not found at "%CD%\.venv".
    echo Run setup first from PowerShell:
    echo   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
    exit /b 1
)

echo [1/4] Pre-compiling Python modules to bytecode...
"%VENV_PY%" -m compileall -q backend frontend scripts

echo [2/4] Starting Voice Clone Defense FastAPI backend on http://127.0.0.1:8000 ...
start "Voice Clone Defense API" cmd /k ""%CD%\%VENV_PY%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

echo [3/4] Waiting for API health check at http://127.0.0.1:8000/health ...
set "API_READY=0"
for /l %%i in (1,1,30) do (
    "%VENV_PY%" -c "import sys, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2); sys.exit(0 if r.status == 200 else 1)" >nul 2>&1
    if !errorlevel! equ 0 (
        set "API_READY=1"
        goto :api_ok
    )
    timeout /t 1 /nobreak >nul
)

:api_ok
if "%API_READY%"=="0" (
    echo [ERROR] FastAPI backend did not respond on http://127.0.0.1:8000/health within 30 seconds.
    echo Check the "Voice Clone Defense API" window for tracebacks or port-in-use errors.
    exit /b 1
)

echo [OK] FastAPI backend is responding.
echo.
echo   Dashboard URL : http://127.0.0.1:8501
echo   API Health    : http://127.0.0.1:8000/health
echo   API Docs      : http://127.0.0.1:8000/docs
echo.
echo   To stop: press Ctrl+C in this window, then close the "Voice Clone Defense API" window.
echo.
echo [4/4] Starting Streamlit UI and opening browser...
start "" "http://127.0.0.1:8501"
"%VENV_PY%" -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
if errorlevel 1 (
    echo [ERROR] Streamlit UI exited with an error.
    exit /b 1
)
