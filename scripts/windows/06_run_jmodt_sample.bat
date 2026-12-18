@echo off
call "%~dp0run.bat" scripts\run.py python scripts\run_jmodt_sample.py --all-local %*
exit /b %ERRORLEVEL%
