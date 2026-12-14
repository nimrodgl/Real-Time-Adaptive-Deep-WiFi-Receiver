@echo off
cd /d "%~dp0"
call _python.cmd receiver_phase_tracker_live_20261203\receiver_python_cnn_matched_20261130\tools\build_host_iq.py --check %*
exit /b %errorlevel%
