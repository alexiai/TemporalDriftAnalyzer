@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed
".venv\Scripts\python.exe" -c "import flask, waitress, pandas, sklearn, scipy, langgraph, langchain_google_genai" >nul 2>nul
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r app\requirements.txt
  if errorlevel 1 goto failed
)
set PORT=8051
echo Open http://127.0.0.1:8051 after the server starts. Keep this window open.
".venv\Scripts\python.exe" app\dashboard.py
if not errorlevel 1 exit /b
:failed
echo Check Python 3.10-3.12 and whether port 8051 is already in use.
pause
