@echo off
rem ===========================================================================================
rem Phases 1-3 of the revision (approved 2026-10-31): stationarity of each kernel (Genton 2001),
rem surrogate tuning + Nystrom landmarks, and the lever table of the loading bill.
rem Usage, in a terminal opened in this "code" folder:
rem     run_levers.bat 10          full run (10 = CPU cores), writes into results_v2
rem     run_levers.bat 10 test     quick test, writes into results_levers_test (results_v2 untouched)
rem Same tie rule and bandwidth grid as run_v2.bat.  Expected time on 10 cores: about 20-40 minutes.
rem ===========================================================================================
setlocal
cd /d "%~dp0..\.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=6
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set OUT=results_v2
set QUICK=
set MAXR=
if /I "%2"=="test" (
  set OUT=results_levers_test
  set QUICK=--quick
  set MAXR=--max-resamples 2
  if not exist results_levers_test mkdir results_levers_test
  copy /Y results_v2\mds_cells.csv results_levers_test\ >nul
  copy /Y results_v2\frontier.csv results_levers_test\ >nul
  copy /Y results_v2\fb_gain.csv results_levers_test\ >nul
  copy /Y results_v2\shots_summary.csv results_levers_test\ >nul
  copy /Y results_v2\v2_reduction_pooled.csv results_levers_test\ >nul
  copy /Y results_v2\design_v2.txt results_levers_test\ >nul
)
echo [%time%] 1/3 stationarity of each kernel
python common_encodings\stationarity_study.py --results %OUT% --out %OUT% %MAXR% > %OUT%\log_stationarity.txt 2>&1 || goto :fail
echo [%time%] 2/3 surrogate tuning and Nystrom landmarks
python design_choices\surrogate_study.py --out %OUT% --n-jobs %NJ% %QUICK% > %OUT%\log_surrogate.txt 2>&1 || goto :fail
echo [%time%] 3/3 lever table
python common_encodings\lever_table.py --results %OUT% > %OUT%\log_lever_table.txt 2>&1 || goto :fail
echo [%time%] done. Results in %OUT%: stat_report.txt, sur_report.txt, lever_report.txt
goto :eof
:fail
echo FAILED - see the last log file in %OUT%
exit /b 1
