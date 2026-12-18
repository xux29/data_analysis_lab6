@echo off
call "%~dp0run.bat" scripts\train_jmodt.py --mode joint %*
exit /b %ERRORLEVEL%
