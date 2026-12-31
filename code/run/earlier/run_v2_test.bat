@echo off
rem Quick check (about 5 minutes) that the revised code runs on this computer. Usage:  run_v2_test.bat
rem Writes into results_v2_test (throw-away). If it ends with TEST PASSED, start run_v2.bat.
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set OUT=results_v2_test
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
if not exist %OUT% mkdir %OUT%
python shared\qkcommon.py --selftest || goto :fail
python common_encodings\multi_dataset_study.py --out %OUT% --quick --n-jobs 2 --extra-baselines --diagnostics > %OUT%\log_multi.txt 2>&1 || goto :fail
python common_encodings\fixed_bandwidth_study.py --out %OUT% --quick --n-jobs 2 > %OUT%\log_fixed.txt 2>&1 || goto :fail
python common_encodings\qubit_scaling_study.py --out %OUT% --quick --n-jobs 2 --extra-baselines > %OUT%\log_qs.txt 2>&1 || goto :fail
python common_encodings\v2_analysis.py --results %OUT% > %OUT%\log_v2.txt 2>&1 || goto :fail
findstr /C:"tie rule = middle" %OUT%\mds_report.txt || goto :fail
echo TEST PASSED - you can now run:  run_v2.bat 10
goto :eof
:fail
echo TEST FAILED - send the newest %OUT%\log_*.txt to Claude.
exit /b 1
