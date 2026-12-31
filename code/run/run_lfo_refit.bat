@echo off
rem Rerun 1 (second referee report, 24 Dec 2026): PLS designs charged for refitting inside every inner fold.
rem Replays shots, device noise and the two noisy controls for the re-selected designs. About 1 hour.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python run\run_lfo.py --n-jobs %NJ% --sub lfo_refit
echo.
echo Finished. Open results_leakfix\lfo_refit\SUMMARY.txt
pause
