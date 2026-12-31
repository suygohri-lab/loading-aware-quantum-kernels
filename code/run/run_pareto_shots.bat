@echo off
rem Finite shots and routed gate counts for the designs selected in results_pareto (needs results_pareto).
rem Usage:  run_pareto_shots.bat 8 test    quick check (under 1 minute)
rem         run_pareto_shots.bat 8         FULL: 10 datasets x 20 resamples (about 5-15 minutes)
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_pareto_shots
set MODE=
if /I "%2"=="test" (
  set OUT=results_pareto_shots_test
  set MODE=--quick
)
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/2 self-test
python design_search\pareto_shots.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
type %OUT%\log_selftest.txt
echo [%time%] 2/2 finite shots (%OUT%)
python design_search\pareto_shots.py --pareto results_pareto --out %OUT% --n-jobs %NJ% %MODE% > %OUT%\log.txt 2>&1 || goto :fail
type %OUT%\log.txt | findstr /C:"reproduction"
echo [%time%] DONE. Tell Claude: %OUT% is ready.
goto :eof
:fail
echo A STEP FAILED - open %OUT%\log.txt (or log_selftest.txt) and send it to Claude.
exit /b 1
