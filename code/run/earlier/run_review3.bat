@echo off
rem Three checks: nested fine grid, headroom on unreduced features, tuning on shot-noisy kernels.
rem Usage (in this code folder):  run_review3.bat 10 test   (quick check, about 2 min)
rem                               run_review3.bat 10        (full runs)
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
for %%D in (results_fg_nested%SFX% results_headroom%SFX% results_noisy_tuning%SFX%) do if not exist %%D mkdir %%D
echo [%time%] 1/3 headroom (classical models on unreduced features)
python common_encodings\headroom_check.py --out results_headroom%SFX% --n-jobs %NJ% %QUICK% > results_headroom%SFX%\log.txt 2>&1 || goto :fail
echo [%time%] 2/3 bandwidth tuning on shot-noisy kernels
python common_encodings\noisy_tuning_check.py --out results_noisy_tuning%SFX% --n-jobs %NJ% %QUICK% > results_noisy_tuning%SFX%\log.txt 2>&1 || goto :fail
echo [%time%] 3/3 nested fine grid (longest step)
python positive_controls\finer_grid_check.py --out results_fg_nested%SFX% --grid nested --n-jobs %NJ% %QUICK% > results_fg_nested%SFX%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Reports: results_headroom%SFX%\hr_report.txt, results_noisy_tuning%SFX%\nt_report.txt, results_fg_nested%SFX%\fg_report.txt
goto :eof
:fail
echo A STEP FAILED - open the log.txt in the newest results_* folder and send it to Claude.
exit /b 1
