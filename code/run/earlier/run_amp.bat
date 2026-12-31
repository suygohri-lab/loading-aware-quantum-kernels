@echo off
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=10
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_amp
set QUICK=
if /I "%2"=="test" (
  set OUT=results_amp_test
  set QUICK=--quick
)
if not exist %OUT% mkdir %OUT%
python common_encodings\amplitude_centred_check.py --out %OUT% --n-jobs %NJ% %QUICK% > %OUT%\log_amp.txt 2>&1 || (echo FAILED - see %OUT%\log_amp.txt & exit /b 1)
echo DONE. Results in %OUT%\amp_report.txt
