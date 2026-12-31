@echo off
rem Projected kernels in the joint search (25 Dec 2026). Usage: run_projected.bat 8
rem Writes only to results_projected. Keep the laptop plugged in. Run again to resume.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python run\run_projected.py --n-jobs %NJ%
echo.
pause
