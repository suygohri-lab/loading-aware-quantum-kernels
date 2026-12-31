@echo off
rem Positive control for the loading-aware search: engineered labels with a built-in quantum advantage.
rem Usage:  run_pareto_control.bat 8 test    quick check (breast cancer, 2 resamples; about 3-5 minutes)
rem         run_pareto_control.bat 8         FULL: 4 datasets x 3 label sets x 20 resamples (about 45-75 minutes)
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_pareto_control
set MODE=
if /I "%2"=="test" (
  set OUT=results_pareto_control_test
  set MODE=--quick
)
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/2 self-test
python positive_controls\pareto_control.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
type %OUT%\log_selftest.txt
echo [%time%] 2/2 positive control (%OUT%)
python positive_controls\pareto_control.py --out %OUT% --n-jobs %NJ% %MODE% > %OUT%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude: %OUT% is ready.
goto :eof
:fail
echo A STEP FAILED - open %OUT%\log.txt (or log_selftest.txt) and send it to Claude.
exit /b 1
