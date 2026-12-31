@echo off
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
rem Part 1 main 16-dataset study re-tuned by balanced accuracy (QK_METRIC=bacc).
rem Same settings as run_v2.bat (tie rule middle, wide s grid). Usage: run_part1_bacc.bat [n_jobs]
set NJ=%1
if "%NJ%"=="" set NJ=6
set OUT=results_part1_bacc
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/3 reproduction check (QK_METRIC=acc on moons and wine must equal results_v2)
set QK_METRIC=acc
python common_encodings\multi_dataset_study.py --out %OUT%\check --datasets moons wine --n-jobs %NJ% --extra-baselines > %OUT%\log_check.txt 2>&1 || goto :fail
python common_encodings\part1_bacc_compare.py --check %OUT%\check >> %OUT%\log_check.txt 2>&1 || goto :fail
echo [%time%] 2/3 full run tuned by balanced accuracy (about 10 min)
set QK_METRIC=bacc
python common_encodings\multi_dataset_study.py --out %OUT% --n-jobs %NJ% --extra-baselines > %OUT%\log_multi_dataset.txt 2>&1 || goto :fail
echo [%time%] 3/3 comparison report
python common_encodings\part1_bacc_compare.py --report %OUT% > %OUT%\log_report.txt 2>&1 || goto :fail
echo [%time%] DONE - see %OUT%\part1_bacc_report.txt
goto :eof
:fail
echo A STEP FAILED - open the log files in %OUT%
