@echo off
rem Sensitivity check of the positive control: RBF and angle kernels re-tuned on the grid extended to s = 64.
rem Usage:  run_edge.bat 10     (reads results_v2\rel_cells.csv, writes rel_edge_*.csv and rel_edge_report.txt)
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=6
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
echo [%time%] extended-grid check
python positive_controls\rel_edge_check.py --out results_v2 --n-jobs %NJ% > results_v2\log_rel_edge.txt 2>&1 || (echo FAILED - see results_v2\log_rel_edge.txt & exit /b 1)
echo [%time%] done. See results_v2\rel_edge_report.txt
