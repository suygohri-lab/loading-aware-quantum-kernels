@echo off
rem PLS + re-uploading (4, 8, 12 qubits) vs PCA in the same circuit and vs classical RBF on the same features.
rem Usage:  run_pls_reupload.bat 8 test    quick check of the setup (1-2 minutes)
rem         run_pls_reupload.bat 8         FULL: 10 datasets x 20 resamples (about 35-50 minutes)
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_pls_reupload
set MODE=
if /I "%2"=="test" (
  set OUT=results_pls_reupload_test
  set MODE=--quick
)
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/2 self-test
python design_choices\pls_reupload_study.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
type %OUT%\log_selftest.txt
echo [%time%] 2/2 study (%OUT%)
python design_choices\pls_reupload_study.py --out %OUT% --n-jobs %NJ% %MODE% > %OUT%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude: %OUT% is ready.
goto :eof
:fail
echo A STEP FAILED - open %OUT%\log.txt (or log_selftest.txt) and send it to Claude.
exit /b 1
