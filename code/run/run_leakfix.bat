@echo off
rem Leak-fix overnight run (pre-submission review, 23 Dec 2026).
rem Usage:  run_leakfix.bat 8        (8 = parallel jobs; about 10 min preflight, then about 12 hours)
rem Wait until the window says "PREFLIGHT PASSED" before you leave the computer.
rem Keep the laptop plugged in and the lid open. The script keeps Windows awake while it runs.
rem If it stops in the night, run the same command again: finished steps are skipped.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python run\run_leakfix.py --n-jobs %NJ%
echo.
echo Finished. Open results_leakfix\SUMMARY.txt
pause
