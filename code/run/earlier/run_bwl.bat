@echo off
rem Reviewer issues F1/F2 (2026-11-01): engineered labels at several labelling bandwidths (0.15, 0.3, 0.7 off the grid, and 1)
rem and IQP labels with L = 1 and 3 layers; surrogate tuning re-tested on all of them.
rem Usage:  run_bwl.bat 10          full run, writes bwl_* into results_v2 (about 20-40 minutes on 10 cores)
rem         run_bwl.bat 10 test     quick test, writes into results_bwl_test
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=6
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_v2
set QUICK=
if /I "%2"=="test" (
  set OUT=results_bwl_test
  set QUICK=--quick
  if not exist results_bwl_test mkdir results_bwl_test
)
echo [%time%] labelling-bandwidth study
python positive_controls\bandwidth_labels.py --out %OUT% --n-jobs %NJ% %QUICK% > %OUT%\log_bwl.txt 2>&1 || (echo FAILED - see %OUT%\log_bwl.txt & exit /b 1)
echo [%time%] done. See %OUT%\bwl_report.txt
