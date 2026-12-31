@echo off
rem Fixed design on 12 new datasets (26 Dec 2026). Usage: run_newdata.bat 8
rem Writes only to results_newdata and data_cache. Keep the laptop plugged in. Run again to resume.
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
python entanglement_price\new_datasets.py all --jobs %NJ%
echo.
pause
