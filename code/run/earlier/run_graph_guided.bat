@echo off
rem Graph-guided ZZ study (which feature pairs to entangle).  Run in this code folder.
rem Usage:  run_graph_guided.bat 8 test    quick check of the setup (2 datasets, 2 folds, under a minute)
rem         run_graph_guided.bat 8         PILOT: pima, breast_cancer, ionosphere, wine; 10 folds (a few minutes)
rem         run_graph_guided.bat 8 full    all 16 datasets, 10 folds x 2 repeats (about 15-30 minutes)
rem The first number is the number of parallel workers (leave a couple of CPU threads free).
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_graph_guided
set MODE=
if /I "%2"=="test" (
  set OUT=results_graph_guided_test
  set MODE=--quick
)
if /I "%2"=="full" (
  set OUT=results_graph_guided_full
  set MODE=--full
)
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/2 self-test
python design_choices\graph_guided_study.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
type %OUT%\log_selftest.txt
echo [%time%] 2/2 study (%OUT%)
python design_choices\graph_guided_study.py --out %OUT% --n-jobs %NJ% %MODE% > %OUT%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Send Claude the folder %OUT% (gg_report.txt, gg_paired.csv, gg_cells.csv, gg_frontier.png).
goto :eof
:fail
echo A STEP FAILED - open %OUT%\log.txt (or log_selftest.txt) and send it to Claude.
exit /b 1
