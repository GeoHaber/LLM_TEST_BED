@echo off
setlocal
title Zen LLM Compare

:: Global llama.cpp defaults (shared across repos)
if "%ZENAI_LLAMA_SERVER%"=="" set "ZENAI_LLAMA_SERVER=C:\Ai\_bin\llama-server.exe"
if "%SWARM_MODELS_DIR%"=="" set "SWARM_MODELS_DIR=C:\Ai\Models"
if "%PATH:C:\Ai\_bin;=%"=="%PATH%" set "PATH=C:\Ai\_bin;%PATH%"

set "ROOT=%~dp0"
:: One interpreter: this project's Python 3.14 venv. No fallback to whatever
:: other Python is installed - that one may lack zen_core_libs or gguf.
set "PYEXE=%ROOT%.venv\Scripts\python.exe"
if not exist "%PYEXE%" goto setup_needed
"%PYEXE%" -c "import zen_core_libs, gguf" >nul 2>&1
if errorlevel 1 goto setup_needed
goto python_ready

:setup_needed
echo.
echo This project's Python 3.14 environment is missing or incomplete:
echo   %ROOT%.venv
echo Set it up once, from this folder:
echo   uv venv --python 3.14 .venv
echo   uv pip install --python .venv\Scripts\python.exe -r requirements.txt -e ..\zen_core_libs --only-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
echo.
pause
exit /b 1

:python_ready
echo Stopping any old servers on port 8123...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /R /C:":8123 .*LISTENING"') do (
    taskkill /PID %%a /F >nul 2>&1
)
timeout /t 1 /nobreak >nul

echo Starting backend on port 8123...
start "Backend" /MIN cmd /c %PYEXE% "%ROOT%comparator_backend.py" 8123

echo Waiting for backend health check...
set "READY="
for /l %%i in (1,1,20) do (
    %PYEXE% -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8123/__health', timeout=2).read()" >nul 2>&1 && (
        set "READY=1"
        goto backend_ready
    )
    timeout /t 1 /nobreak >nul
)

:backend_ready
if not defined READY (
    echo.
    echo Backend did not come up in time. Running it in this window so the error is visible...
    %PYEXE% "%ROOT%comparator_backend.py" 8123
    exit /b %errorlevel%
)

echo Opening browser...
start http://127.0.0.1:8123/

echo.
echo Backend running at http://127.0.0.1:8123
echo This launcher can be closed. The backend will keep running in its own window.
exit /b 0
