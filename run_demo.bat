@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 start_demo.py
) else (
    py -X utf8 start_demo.py
)
if errorlevel 1 pause
