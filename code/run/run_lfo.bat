@echo off
rem Leak fix only replays (24 Dec 2026): shots, device, two noisy controls. About 1 hour.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python run\run_lfo.py --n-jobs %NJ%
echo.
echo Finished. Open results_leakfix\lfo\SUMMARY.txt
pause
