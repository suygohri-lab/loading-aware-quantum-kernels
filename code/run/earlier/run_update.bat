@echo off
rem Re-runs only what changed in the last round (about 1 hour). Usage:  run_update.bat 6
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=6
if not exist results mkdir results
set SUP=C:\Users\ASUS\Downloads\qml_paper_package\paper\supplement

echo [%time%] multi_dataset_study (adds haberman and ilpd)
python common_encodings\multi_dataset_study.py --out results --n-jobs %NJ% > results\log_multi_dataset.txt 2>&1 || goto :fail
echo [%time%] device replay with shot-only control
python common_encodings\shots_device_study.py --out results --part device --R-device 10 --n-jobs %NJ% > results\log_device.txt 2>&1 || goto :fail
echo [%time%] frontier and figures
python common_encodings\cost_frontier.py --results results --paper-supplement "%SUP%" --acc-source mds > results\log_frontier.txt 2>&1 || goto :fail
python figures\earlier\make_figures.py --results results --out results\figs > results\log_figures.txt 2>&1 || goto :fail
echo [%time%] ALL DONE. Send the whole results folder.
goto :eof

:fail
echo [%time%] A STEP FAILED - open the newest results\log_*.txt and send it to Claude.
exit /b 1
