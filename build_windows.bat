@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment not found. Run setup_windows.ps1 first.
    exit /b 1
)

echo [1/2] Compiling all Python modules to .pyc bytecode...
"%VENV_PY%" -m compileall -q backend frontend scripts tests
if errorlevel 1 (
    echo [ERROR] Compilation failed.
    exit /b 1
)

echo [2/2] Running verification test suite...
"%VENV_PY%" -m pytest -q
if errorlevel 1 (
    echo [ERROR] Tests failed.
    exit /b 1
)

echo [OK] Build and tests passed. Run start_windows.bat to launch the application.
