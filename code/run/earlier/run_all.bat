@echo off
rem Full rerun of every study, in dependency order. Usage:  run_all.bat 6   (6 = CPU cores to use)
rem Needs: pip install -r requirements.txt ; pip install pennylane ; python shared\qkcommon.py --selftest
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=4
if not exist results mkdir results

rem cost_frontier.py still reads tab_accuracy_tuned.csv from this folder (see STUDY_GUIDE.md section 7)
set SUP=C:\Users\ASUS\Downloads\qml_paper_package\paper\supplement

echo [%time%] 1/13 environment report
python shared\environment_report.py --out results > results\log_env.txt 2>&1 || goto :fail
echo [%time%] 2/13 gate counts
python common_encodings\gate_counts.py --out results > results\log_gate_counts.txt 2>&1 || goto :fail
echo [%time%] 3/13 amplitude loading counts (H1)
python common_encodings\loading_counts.py --out results > results\log_loading.txt 2>&1 || goto :fail
echo [%time%] 4/13 gram spread and shots per circuit
python shared\gram_spread.py --out results > results\log_gram_spread.txt 2>&1 || goto :fail
echo [%time%] 5/13 main 16-dataset study
python common_encodings\multi_dataset_study.py --out results --n-jobs %NJ% > results\log_multi_dataset.txt 2>&1 || goto :fail
echo [%time%] 6/13 fixed-bandwidth reference
python common_encodings\fixed_bandwidth_study.py --out results --n-jobs %NJ% > results\log_fixed_bandwidth.txt 2>&1 || goto :fail
echo [%time%] 7/13 qubit scaling
python common_encodings\qubit_scaling_study.py --out results --n-jobs %NJ% > results\log_qubit_scaling.txt 2>&1 || goto :fail
echo [%time%] 8/13 reduction before loading (H2)
python common_encodings\reduction_study.py --out results --n-jobs %NJ% --latent > results\log_reduction.txt 2>&1 || goto :fail
echo [%time%] 9/13 finite shots and device replay (H3)
python common_encodings\shots_device_study.py --out results --part both --R 10 --R-device 10 --n-jobs %NJ% > results\log_shots_device.txt 2>&1 || goto :fail
echo [%time%] 10/13 device re-analysis
python common_encodings\device_reanalysis.py --out results > results\log_device_reanalysis.txt 2>&1 || goto :fail
echo [%time%] 11/13 cost frontier
python common_encodings\cost_frontier.py --results results --paper-supplement "%SUP%" --acc-source mds > results\log_frontier.txt 2>&1 || goto :fail
echo [%time%] 12/13 figures
python figures\earlier\make_figures.py --results results --out results\figs > results\log_figures.txt 2>&1 || goto :fail
echo [%time%] 13/13 tables
python figures\earlier\make_tables.py --results results --out results\tables > results\log_tables.txt 2>&1 || goto :fail
echo [%time%] ALL DONE. Copy results\figs and results\tables into paper\manuscript and recompile.
goto :eof

:fail
echo [%time%] A STEP FAILED - open the newest results\log_*.txt.
exit /b 1
