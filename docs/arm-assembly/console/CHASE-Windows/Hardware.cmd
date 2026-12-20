@echo off
setlocal
cd /d "%~dp0"
title CHASE Console - Control, Training and Autonomous
set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Extract CHASE-Windows into Desktop\CHASE-Arm beside .venv.
  pause
  exit /b 1
)
if not "%~1"=="" set "CHASE_PORT=%~1"
if not defined CHASE_PORT (
  echo Pass the verified COM port as the first argument.
  exit /b 2
)
echo Checking "%CHASE_PORT%". This launch does not enable torque.
"%PY%" chase.py --dry --port "%CHASE_PORT%"
if errorlevel 1 (
  echo Check the arm, power and "%CHASE_PORT%". Close any other controller before retrying.
  pause
  exit /b 1
)
"%PY%" chase.py --hardware --port "%CHASE_PORT%"
if errorlevel 1 pause
