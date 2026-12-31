@echo off
rem Why point-by-point noise costs less accuracy (30 Dec 2026). Usage: run_noise_structure.bat 8
rem Writes only to results_noise_structure. Keep the laptop plugged in. Run again to resume.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python finite_shots\noise_structure.py all --jobs %NJ%
echo.
pause
