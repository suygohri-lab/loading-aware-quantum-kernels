@echo off
rem One-study overnight rerun: every experiment selected by balanced accuracy on the full dataset sets.
rem Usage:  run_onestudy.bat 8        (8 = parallel jobs; about 10 min preflight, then about 7 hours)
rem Wait until the window says "PREFLIGHT PASSED" (about 10 minutes) before you leave the computer.
rem Keep the laptop plugged in and the lid open. The script keeps Windows awake while it runs.
rem If it stops in the night, run the same command again: finished steps are skipped.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python run\run_onestudy.py --n-jobs %NJ%
echo.
echo Finished. Open results_onestudy\SUMMARY.txt
pause
