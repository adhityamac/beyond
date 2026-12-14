@echo off
setlocal

set "REPO_ROOT=%~dp0"
set "PYTHONW=%REPO_ROOT%.venv\Scripts\pythonw.exe"

if not exist "%PYTHONW%" (
    echo [ERROR] Missing virtual environment: "%PYTHONW%" 1>&2
    echo Create it first, e.g.: python -m venv .venv ^&^& .venv\Scripts\pip install -e . 1>&2
    exit /b 1
)

pushd "%REPO_ROOT%" || exit /b 1
start "" "%PYTHONW%" -m beyond %*
set "LAUNCH_RC=%ERRORLEVEL%"
popd

exit /b %LAUNCH_RC%
