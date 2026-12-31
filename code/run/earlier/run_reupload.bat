@echo off
rem Re-uploading (G) at 4, 8 and 12 qubits vs a classical RBF on the same features.  Run in this code folder.
rem Usage:  run_reupload.bat 8 test    quick check of the setup (1-2 minutes)
rem         run_reupload.bat 8         FULL: 10 datasets x 20 resamples, two scalings (about 20-40 minutes in total)
rem The first number is the number of parallel workers.
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
if /I "%2"=="test" goto :test
for %%D in (results_reupload results_reupload_common) do if not exist %%D mkdir %%D
echo [%time%] 0/2 self-test
python design_choices\reupload_scaling_study.py --selftest > results_reupload\log_selftest.txt 2>&1 || goto :fail
type results_reupload\log_selftest.txt
echo [%time%] 1/2 per-component scaling (main-study convention)
python design_choices\reupload_scaling_study.py --out results_reupload --n-jobs %NJ% > results_reupload\log.txt 2>&1 || goto :fail
echo [%time%] 2/2 common scaling (keeps the PCA variance ratios)
python design_choices\reupload_scaling_study.py --out results_reupload_common --scale common --n-jobs %NJ% > results_reupload_common\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude: results_reupload and results_reupload_common are ready.
goto :eof
:test
if not exist results_reupload_test mkdir results_reupload_test
python design_choices\reupload_scaling_study.py --selftest || goto :fail
python design_choices\reupload_scaling_study.py --out results_reupload_test --quick --n-jobs %NJ% > results_reupload_test\log.txt 2>&1 || goto :fail
echo [%time%] TEST DONE. Now run: run_reupload.bat %NJ%
goto :eof
:fail
echo A STEP FAILED - open the log.txt in the newest results_reupload* folder and send it to Claude.
exit /b 1
