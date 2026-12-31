@echo off
rem Dense angle encoding (F) and re-uploading (G): 8 features in 4 qubits.  Run in this code folder.
rem Usage:  run_dense.bat 8 test     quick check of the setup (2 datasets, 2 folds, under a minute)
rem         run_dense.bat 8 pilot    pima, breast_cancer, ionosphere, wine; 10 folds (about 1-2 minutes)
rem         run_dense.bat 8          FULL: 10 datasets with >= 8 features, 10 folds x 2 (about 5-10 minutes)
rem The first number is the number of parallel workers.
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_dense
set MODE=
if /I "%2"=="test" (
  set OUT=results_dense_test
  set MODE=--quick
)
if /I "%2"=="pilot" (
  set OUT=results_dense_pilot
  set MODE=--pilot
)
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/2 self-test
python design_choices\dense_encoding_study.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
type %OUT%\log_selftest.txt
echo [%time%] 2/2 study (%OUT%)
python design_choices\dense_encoding_study.py --out %OUT% --n-jobs %NJ% %MODE% > %OUT%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude the folder %OUT% is ready (de_report.txt, de_summary.png).
goto :eof
:fail
echo A STEP FAILED - open %OUT%\log.txt (or log_selftest.txt) and send it to Claude.
exit /b 1
