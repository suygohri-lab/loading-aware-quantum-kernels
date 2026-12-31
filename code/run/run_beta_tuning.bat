@echo off
rem Load once and tune only the kernel width (28 Dec 2026). Usage: run_beta_tuning.bat 8
rem Writes only to results_beta_tuning. Keep the laptop plugged in. Run again to resume.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python fixed_bandwidth\beta_tuning.py all --jobs %NJ%
echo.
pause
