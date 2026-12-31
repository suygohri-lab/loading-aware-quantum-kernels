@echo off
rem Why the CZ gain disappears at finite shots (30 Dec 2026). Usage: run_cz_mechanism.bat 8
rem Writes only to results_cz_mechanism. Keep the laptop plugged in. Run again to resume.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python finite_shots\cz_mechanism.py all --jobs %NJ%
echo.
pause
