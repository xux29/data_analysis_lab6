@echo off
call "%~dp0run.bat" scripts\run.py python scripts\verify_environment.py %*
exit /b %ERRORLEVEL%
