@echo off
REM Finite-shot study of the fixed encodings on all 20 datasets, 20 splits, balanced accuracy.
REM Usage:  run_shots_20.bat [n_jobs]      (default 10 parallel jobs)
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=10
set QK_METRIC=bacc
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_shots_20
if not exist %OUT% mkdir %OUT%
echo Started %date% %time% > %OUT%\log_shots_20.txt
python common_encodings\shots_device_study.py --out %OUT% --part shots --R 20 --shots 100 1000 2000 3000 5000 10000 20000 50000 100000 --shot-datasets moons circles breast_cancer iris wine digits38 digits17 digits49 ionosphere sonar banknote pima blood haberman ilpd spambase pneumonia breast_us ecg200 forda --n-jobs %NJ% >> %OUT%\log_shots_20.txt 2>&1 || (echo FAILED - see %OUT%\log_shots_20.txt & exit /b 1)
python common_encodings\shot_matched_bill.py --results results_v2 --shots-dir %OUT% --rbf-cells results_part1_bacc\mds_cells.csv results_modalities_main\mds_cells.csv --metric bacc >> %OUT%\log_shots_20.txt 2>&1 || (echo FAILED - see %OUT%\log_shots_20.txt & exit /b 1)
echo Finished %date% %time% >> %OUT%\log_shots_20.txt
echo DONE. Results in %OUT%\shotbill_report.txt
