@echo off
setlocal
cd /d "%~dp0..\.."
set "PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo ERROR: Missing interpreter: %PYTHON%
  if not defined LAB_NO_PAUSE pause
  exit /b 2
)
set "PYTHONUTF8=1"
"%PYTHON%" %*
set "RESULT=%ERRORLEVEL%"
echo.
if "%RESULT%"=="0" (echo Completed.) else (echo FAILED. Exit code: %RESULT%. Read the error above.)
if not defined LAB_NO_PAUSE pause
exit /b %RESULT%
