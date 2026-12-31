@echo off
rem Data-type check: medical images (MedMNIST: PneumoniaMNIST, BreastMNIST) and time series (UCR ECG200, FordA).
rem Same protocol as the main comparison (balanced-accuracy tuning) and the loading-aware design search.
rem Usage: run_modalities.bat 8      (about 45-75 minutes; downloads about 60 MB the first time)
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set QK_METRIC=bacc
set DS=pneumonia breast_us ecg200 forda
set OUT1=results_modalities_main
set OUT2=results_modalities_pareto
if not exist %OUT1% mkdir %OUT1%
if not exist %OUT2% mkdir %OUT2%
echo [%time%] 0/3 install the medmnist package (gives the official download addresses)
python -m pip install --quiet medmnist > %OUT1%\log_pip.txt 2>&1 || goto :fail
echo [%time%] 1/3 download and check the four datasets
python -c "from datasets_cv import load_full; [print(load_full(n)[2]) for n in '%DS%'.split()]" > %OUT1%\log_data.txt 2>&1 || goto :fail
type %OUT1%\log_data.txt
echo [%time%] 2/3 main comparison on the new data types
python common_encodings\multi_dataset_study.py --out %OUT1% --datasets %DS% --n-jobs %NJ% --extra-baselines > %OUT1%\log.txt 2>&1 || goto :fail
echo [%time%] 3/3 loading-aware design search on the new data types
python design_search\pareto_search.py --out %OUT2% --datasets %DS% --n-jobs %NJ% > %OUT2%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude: the data-type check is ready.
goto :eof
:fail
echo A STEP FAILED - open the log files in %OUT1% and %OUT2% and send them to Claude.
exit /b 1
