@echo off
rem Bias-corrected device-model replay (FakeFez / FakeSherbrooke / FakeCusco, as in Part 1) of the Part-2 designs (needs results_pareto).
rem Usage:  run_pareto_device_bc.bat 8 test    quick check (1 dataset, 1 resample, 1 backend; about 1-2 minutes)
rem         run_pareto_device_bc.bat 8         FULL: 4 datasets x 10 resamples x 3 backends (about 25-45 minutes)
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_pareto_device_bc
set MODE=
if /I "%2"=="test" (
  set OUT=results_pareto_device_bc_test
  set MODE=--quick
)
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/2 self-test
python design_search\pareto_device.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
type %OUT%\log_selftest.txt
echo [%time%] 2/2 device-model replay (%OUT%)
python design_search\pareto_device.py --pareto results_pareto --out %OUT% --previous results_pareto_device --n-jobs %NJ% %MODE% > %OUT%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude: %OUT% is ready.
goto :eof
:fail
echo A STEP FAILED - open %OUT%\log.txt (or log_selftest.txt) and send it to Claude.
exit /b 1
