@echo off
call "%~dp0run.bat" scripts\run_bitrack_sample.py --all-local %*
exit /b %ERRORLEVEL%
