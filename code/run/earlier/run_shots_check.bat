@echo off
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=10
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_shots_check
if not exist %OUT% mkdir %OUT%
python common_encodings\shots_device_study.py --out %OUT% --part shots --R 10 --shots 50000 100000 --n-jobs %NJ% > %OUT%\log_shots_check.txt 2>&1 || (echo FAILED - see %OUT%\log_shots_check.txt & exit /b 1)
echo DONE. Results in %OUT%\shots_device_report.txt
