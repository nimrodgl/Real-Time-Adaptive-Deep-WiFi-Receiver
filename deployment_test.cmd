@echo off
cd /d "%~dp0"
call _python.cmd deployment_test.py %*
exit /b %errorlevel%
