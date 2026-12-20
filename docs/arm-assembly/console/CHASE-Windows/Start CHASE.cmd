@echo off
setlocal
cd /d "%~dp0"
set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Place CHASE-Windows inside Desktop\CHASE-Arm beside .venv.
  pause
  exit /b 1
)
"%PY%" chase.py
if errorlevel 1 pause
