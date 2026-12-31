@echo off
rem Lever 2 (better reduction to 4 features) and lever 1 (more data via Nystrom at a fixed loading budget).
rem Usage:  run_levers12.bat 8 test    quick check of both scripts (about 1 minute)
rem         run_levers12.bat 8         FULL: lever 2 (about 3-5 min), then lever 1 (about 10-20 min)
rem The first number is the number of parallel workers.  Lever 1 holds large kernel matrices (spambase, 3,700
rem points): if the computer runs short of memory, use fewer workers, e.g. run_levers12.bat 4
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set SFX=
set QUICK=
if /I "%2"=="test" (
  set SFX=_test
  set QUICK=--quick
)
for %%D in (results_reduce%SFX% results_datasize%SFX%) do if not exist %%D mkdir %%D
echo [%time%] self-tests
python design_choices\reduction_methods_study.py --selftest > results_reduce%SFX%\log_selftest.txt 2>&1 || goto :fail
python design_choices\data_size_study.py --selftest > results_datasize%SFX%\log_selftest.txt 2>&1 || goto :fail
type results_reduce%SFX%\log_selftest.txt results_datasize%SFX%\log_selftest.txt
echo [%time%] 1/2 lever 2: reduction methods at 4 qubits
python design_choices\reduction_methods_study.py --out results_reduce%SFX% --n-jobs %NJ% %QUICK% > results_reduce%SFX%\log.txt 2>&1 || goto :fail
echo [%time%] 2/2 lever 1: more data via Nystrom (longest step)
python design_choices\data_size_study.py --out results_datasize%SFX% --n-jobs %NJ% %QUICK% > results_datasize%SFX%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude: results_reduce%SFX% and results_datasize%SFX% are ready.
goto :eof
:fail
echo A STEP FAILED - open the log.txt in the newest results_reduce* or results_datasize* folder and send it to Claude.
exit /b 1
