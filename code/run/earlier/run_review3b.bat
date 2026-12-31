@echo off
rem Two checks: subsampling seeds (item 15) and the higher-dimensional task (item 16).
rem Usage (in this code folder):  run_review3b.bat 10 test   (quick check, about 1 min)
rem                               run_review3b.bat 10        (full runs)
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=10
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set SFX=
set QUICK=
if /I "%2"=="test" (
  set SFX=_test
  set QUICK=--quick
)
for %%D in (results_seeds%SFX% results_highdim%SFX%) do if not exist %%D mkdir %%D
echo [%time%] 1/2 subsampling seeds 2027-2029 on the six datasets with more than 500 points
python common_encodings\seed_check.py --results results_v2 --out results_seeds%SFX% --n-jobs %NJ% %QUICK% > results_seeds%SFX%\log.txt 2>&1 || goto :fail
echo [%time%] 2/2 higher-dimensional task (all features, no PCA)
python common_encodings\highdim_check.py --out results_highdim%SFX% --n-jobs %NJ% %QUICK% > results_highdim%SFX%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Reports: results_seeds%SFX%\seed_report.txt, results_highdim%SFX%\hd_report.txt
goto :eof
:fail
echo A STEP FAILED - open the log.txt in the newest results_* folder and send it to Claude.
exit /b 1
