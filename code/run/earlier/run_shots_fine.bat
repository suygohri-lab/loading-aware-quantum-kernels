@echo off
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=10
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_shots_fine
set QUICK=
if /I "%2"=="test" (
  set OUT=results_shots_fine_test
  set QUICK=--quick
)
if not exist %OUT% mkdir %OUT%
python common_encodings\shots_device_study.py --out %OUT% --part shots --R 10 --shots 100 1000 2000 3000 5000 10000 20000 50000 --n-jobs %NJ% %QUICK% > %OUT%\log_shots_fine.txt 2>&1 || (echo FAILED - see %OUT%\log_shots_fine.txt & exit /b 1)
python common_encodings\shot_matched_bill.py --results results_v2 --shots-dir %OUT% >> %OUT%\log_shots_fine.txt 2>&1 || (echo FAILED - see %OUT%\log_shots_fine.txt & exit /b 1)
echo DONE. Results in %OUT%\shotbill_report.txt
