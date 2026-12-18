@echo off
call "%~dp0run.bat" scripts\prepare_training.py %*
exit /b %ERRORLEVEL%
