@echo off
rem Real-hardware check of the selected design on IBM Quantum (needs results_pareto and a saved IBM account).
rem   run_ibm_check.bat prepare          build circuits offline, show the expected result (no account, no runtime)
rem   run_ibm_check.bat simulate         whole pipeline on simulated shot noise (no account, no runtime)
rem   run_ibm_check.bat pilot            40 circuits on the device; prints the runtime of the full run (uses < 1 minute)
rem   run_ibm_check.bat run 500          submit the full run with 500 shots per circuit (choose from the pilot estimate)
rem   run_ibm_check.bat collect          fetch the results and write results_ibm\hw_report.txt
rem Optional 3rd argument for pilot/run: backend name, e.g.  run_ibm_check.bat pilot 500 ibm_kingston
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set STEP=%1
set SHOTS=%2
if "%SHOTS%"=="" set SHOTS=500
set BK=
if not "%3"=="" set BK=--backend %3
if not exist results_ibm mkdir results_ibm
python hardware\ibm_hardware_check.py --%STEP% --shots %SHOTS% %BK% || goto :fail
goto :eof
:fail
echo The step failed - send the messages above to Claude.
exit /b 1
