@echo off
call "%~dp0run.bat" scripts\train_jmodt.py --mode finetune %*
exit /b %ERRORLEVEL%
