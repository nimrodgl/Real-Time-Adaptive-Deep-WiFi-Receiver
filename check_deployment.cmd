@echo off
cd /d "%~dp0"
call _python.cmd verify.py --deployment %*
exit /b %errorlevel%
