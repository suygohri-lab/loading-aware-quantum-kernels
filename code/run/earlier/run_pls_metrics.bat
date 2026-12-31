@echo off
rem Precision, recall, F1, AUC and ROC curves for results_pls_reupload (refits the stored models, no re-tuning).
rem Usage:  run_pls_metrics.bat 8      (about 3-6 minutes)
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
echo [%time%] refitting the stored models of results_pls_reupload
python design_choices\pls_reupload_metrics.py --results results_pls_reupload --n-jobs %NJ% > results_pls_reupload\log_metrics.txt 2>&1 || goto :fail
type results_pls_reupload\log_metrics.txt | findstr /C:"reproduction"
echo [%time%] DONE. Tell Claude: the metrics in results_pls_reupload are ready.
goto :eof
:fail
echo A STEP FAILED - open results_pls_reupload\log_metrics.txt and send it to Claude.
exit /b 1
