@echo off
chcp 65001 >nul
rem ============================================================
rem  TCM ancient-book OCR + knowledge-graph prototype - launcher
rem  1. Double-click this file
rem  2. Browser opens http://127.0.0.1:8100
rem  3. Keep this window open while the service runs
rem  Requires Python 3.10+ and: pip install -r requirements.txt
rem  Port: 8100 by default (matches README and demo URLs).
rem        If busy, tries 8000 / 8101 / 8102 / 8103.
rem        Override with:  set TCM_PORT=8123
rem  Keep this file ASCII-only: cmd.exe decodes .bat with the system
rem  ANSI codepage, so non-ASCII here corrupts parsing. The Chinese
rem  banner is printed by app/main.py instead.
rem ============================================================
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

rem ---- LLM: local Ollama (qwen2.5:7b) ----
rem Without this the chat page shows 'AI assistant not ready'.
rem Needs Ollama running on 127.0.0.1:11434:
rem   ollama pull qwen2.5:7b      (already done on this machine)
rem To disable and go back to rules-only:  set TCM_LLM_BACKEND=none
if not defined TCM_LLM_BACKEND set "TCM_LLM_BACKEND=ollama"
if not defined TCM_LLM_MODEL set "TCM_LLM_MODEL=qwen2.5:7b"

rem Prefer the project virtualenv .venv, then the sibling main project venv, then system python
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto have_py
set "PY=%~dp0..\TCM-OCR-Knowledge-Graph\.venv\Scripts\python.exe"
if exist "%PY%" goto have_py
set "PY=python"
where python >nul 2>&1 || goto no_python

:have_py
"%PY%" -c "import fastapi, uvicorn, multipart" >nul 2>&1
if errorlevel 1 goto no_deps
rem Pick a free port: TCM_PORT first, else first free of 8100/8000/8101/8102/8103
set "PORT=%TCM_PORT%"
if defined PORT goto have_port
for %%P in (8100 8000 8101 8102 8103) do (
  if not defined PORT (
    netstat -ano | findstr /C:"LISTENING" | findstr /C:":%%P " >nul 2>&1
    if errorlevel 1 set "PORT=%%P"
  )
)
if not defined PORT goto no_port
:have_port

if not "%PORT%"=="8100" echo   [note] port 8100 is busy, using %PORT% instead.

echo.
echo   Starting the TCM prototype ...
echo   URL:   http://127.0.0.1:%PORT%
echo   Mode:  local OCR (rapidocr) / demo pages / AI assistant (Ollama)
echo   Note:  for research reference only, not medical advice
echo.

if not "%TCM_NO_BROWSER%"=="1" start "" /b cmd /c "ping -n 4 127.0.0.1 >nul & start http://127.0.0.1:%PORT%"

"%PY%" app\main.py --port %PORT%
pause
exit /b

:no_port
echo [ERROR] ports 8100 / 8000 / 8101 / 8102 / 8103 are all in use.
echo         Close the other service, or run: set TCM_PORT=8123
pause
exit /b 1

:no_deps
echo [ERROR] The selected Python is missing FastAPI/uvicorn/python-multipart.
echo         Local venv:  .venv\Scripts\python.exe
echo         Fallback:    ..\TCM-OCR-Knowledge-Graph\.venv\Scripts\python.exe
echo         Fix:         install the requirements into the selected environment.
pause
exit /b 1

:no_python
echo [ERROR] Python not found. Install Python 3.10+ and tick "Add python.exe to PATH".
pause
exit /b 1
