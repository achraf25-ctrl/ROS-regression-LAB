@echo off
setlocal
cd /d "%~dp0"
if not exist "%CD%\temp" mkdir "%CD%\temp"
set "TEMP=%CD%\temp"
set "TMP=%TEMP%"
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" mission.py --benchmark
pause
