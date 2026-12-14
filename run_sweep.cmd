@echo off
cd /d "%~dp0"
call _python.cmd experiments\residual_bong_sdr_20261204\run.py %*
exit /b %errorlevel%
