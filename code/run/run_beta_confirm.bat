@echo off
rem Confirmation run: load once at s = 0.5 (28 Dec 2026). Usage: run_beta_confirm.bat 8
rem Writes only to results_beta_confirm and data_cache. Keep the laptop plugged in. Run again to resume.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python fixed_bandwidth\beta_confirm.py all --jobs %NJ%
echo.
pause
