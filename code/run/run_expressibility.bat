@echo off
rem Expressibility (KL to Haar) of every design searched in results_pareto, at its tuned bandwidth (needs results_pareto).
rem Usage:  run_expressibility.bat 8      (about 3-8 minutes)
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=8
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_expressibility
if not exist %OUT% mkdir %OUT%
echo [%time%] 1/2 self-test
python design_search\expressibility_study.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
type %OUT%\log_selftest.txt
echo [%time%] 2/2 expressibility (%OUT%)
python design_search\expressibility_study.py --pareto results_pareto --out %OUT% --n-jobs %NJ% > %OUT%\log.txt 2>&1 || goto :fail
echo [%time%] DONE. Tell Claude: %OUT% is ready.
goto :eof
:fail
echo A STEP FAILED - open %OUT%\log.txt (or log_selftest.txt) and send it to Claude.
exit /b 1
