@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python install.py
) else (
  py -3.14 install.py
)
exit /b %errorlevel%
