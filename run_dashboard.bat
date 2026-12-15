@echo off
setlocal
cd /d "%~dp0"
if not exist "%CD%\temp" mkdir "%CD%\temp"
set "TEMP=%CD%\temp"
set "TMP=%TEMP%"
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=D:\ROS regression LAB\.venv\Scripts\python.exe"
if not exist "%PY%" (
 echo Python environment missing. See START_HERE.md
 pause
 exit /b 1
)
"%PY%" -m streamlit run studio.py --server.port 8510
pause
