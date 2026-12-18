@echo off
setlocal
cd /d "%~dp0"
:menu
cls
echo Lab06 - RTX 5080 local environment
echo See docs\training.md for instructions and prerequisites.
echo.
echo 1. Open configured terminal
echo 2. Check GPU, extensions and sample data
echo 3. Download FULL training data and convert it (large download)
echo 4. Train JMODT - finetune, 50 epochs (requires option 3)
echo 5. Train JMODT - joint, 50 epochs (requires option 3)
echo 6. Run BiTrack on ALL complete local sequences
echo 7. Run JMODT on ALL complete local sequences
echo 8. Evaluate trained JMODT - finetune
echo 9. Evaluate trained JMODT - joint
echo Q. Quit
choice /c 123456789Q /n /m "Choose: "
if errorlevel 10 exit /b 0
if errorlevel 9 (call scripts\windows\run.bat scripts\eval_jmodt_trained.py --mode joint & goto menu)
if errorlevel 8 (call scripts\windows\run.bat scripts\eval_jmodt_trained.py --mode finetune & goto menu)
if errorlevel 7 (call scripts\windows\06_run_jmodt_sample.bat & goto menu)
if errorlevel 6 (call scripts\windows\05_run_bitrack_sample.bat & goto menu)
if errorlevel 5 (call scripts\windows\04_train_jmodt_joint.bat & goto menu)
if errorlevel 4 (call scripts\windows\03_train_jmodt_finetune.bat & goto menu)
if errorlevel 3 (call scripts\windows\02_prepare_full_training.bat & goto menu)
if errorlevel 2 (call scripts\windows\01_check_environment.bat & goto menu)
if errorlevel 1 (call scripts\windows\00_open_environment.bat & goto menu)
