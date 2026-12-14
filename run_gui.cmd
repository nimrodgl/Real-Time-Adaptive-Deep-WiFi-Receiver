@echo off
cd /d "%~dp0"
call _python.cmd run_gui.py %*
exit /b %errorlevel%
