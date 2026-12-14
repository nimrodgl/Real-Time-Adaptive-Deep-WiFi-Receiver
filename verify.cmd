@echo off
cd /d "%~dp0"
call _python.cmd verify.py %*
exit /b %errorlevel%
