@echo off
rem Noisy positive control: G(4,1) engineered labels on FakeFez / FakeSherbrooke replays (needs results_pareto_control).
rem Usage:  run_noisy_control.bat 8 test    quick check (1 dataset, 1 resample, 1 backend; about 1 minute)
rem         run_noisy_control.bat 8         FULL: 4 datasets x 10 resamples x 2 backends (about 15-30 minutes)
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_noisy_control
set MODE=
if /I "%2"=="test" (
  set OUT=results_noisy_control_test
  set MODE=--quick
)
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/2 self-test
python positive_controls\noisy_control.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
type %OUT%\log_selftest.txt
echo [%time%] 2/2 noisy positive control (%OUT%)
python positive_controls\noisy_control.py --control results_pareto_control --out %OUT% --n-jobs %NJ% %MODE% > %OUT%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude: %OUT% is ready.
goto :eof
:fail
echo A STEP FAILED - open %OUT%\log.txt (or log_selftest.txt) and send it to Claude.
exit /b 1
