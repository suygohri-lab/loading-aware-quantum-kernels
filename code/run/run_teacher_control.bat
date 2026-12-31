@echo off
rem Positive controls with TEACHER-STUDENT labels (QK_LABELS=teacher): labels are a random function of the quantum
rem kernel, f = K_Q a, thresholded at the median; the RBF kernel takes no part in building them.
rem Step 1: noise-free control of the search (4 datasets x 3 label sets x 20 resamples, about 60-90 min).
rem Step 2: noisy control on FakeFez / FakeSherbrooke (4 datasets x 10 resamples, about 15-30 min).
rem Usage:  run_teacher_control.bat 8
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set QK_LABELS=teacher
set OUT1=results_pareto_control_teacher
set OUT2=results_noisy_control_teacher
if not exist %OUT1% mkdir %OUT1%
if not exist %OUT2% mkdir %OUT2%
echo [%time%] 1/3 self-test
python positive_controls\pareto_control.py --selftest > %OUT1%\log_selftest.txt 2>&1 || goto :fail
type %OUT1%\log_selftest.txt
echo [%time%] 2/3 noise-free positive control, teacher labels (about 60-90 min)
python positive_controls\pareto_control.py --out %OUT1% --n-jobs %NJ% > %OUT1%\log.txt 2>&1 || goto :fail
echo [%time%] 3/3 noisy positive control, teacher labels (about 15-30 min)
python positive_controls\noisy_control.py --control %OUT1% --out %OUT2% --n-jobs %NJ% > %OUT2%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude: the teacher-label controls are ready.
goto :eof
:fail
echo A STEP FAILED - open the log.txt files in %OUT1% and %OUT2% and send them to Claude.
exit /b 1
