@echo off
rem Device-model replay of graph-guided entanglement (FakeFez, FakeSherbrooke; Part-1 replay method).
rem Usage:  run_graph_device.bat 8 timing     ONE resample on one backend; prints the time of the full run (10-20 min)
rem         run_graph_device.bat 8 5          FULL with 5 resamples per dataset (use 3 if the timing says too long)
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
if /I "%2"=="timing" (
  set OUT=results_graph_device_timing
  set MODE=--timing --R 5
) else (
  set OUT=results_graph_device
  set MODE=--R %2
  if "%2"=="" set MODE=--R 5
)
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/2 self-test
python design_choices\graph_device.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
type %OUT%\log_selftest.txt
echo [%time%] 2/2 graph device replay (%OUT%)
python design_choices\graph_device.py --out %OUT% --n-jobs %NJ% %MODE% > %OUT%\log.txt 2>&1 || goto :fail
type %OUT%\log.txt | findstr /C:"TIMING"
echo [%time%] DONE. Tell Claude: %OUT% is ready.
goto :eof
:fail
echo A STEP FAILED - open %OUT%\log.txt (or log_selftest.txt) and send it to Claude.
exit /b 1
