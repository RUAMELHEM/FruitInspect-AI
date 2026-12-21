@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
 ".venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8177
) else (
 python -m uvicorn backend.app:app --host 127.0.0.1 --port 8177
)
if errorlevel 1 pause


