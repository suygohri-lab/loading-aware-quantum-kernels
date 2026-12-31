@echo off
rem ===========================================================================================
rem Phase 4 (approved 2026-10-31): positive control on engineered labels (relabel_study.py) and
rem the rank / effective dimension of the fidelity Gram matrices (rank_check.py).
rem Usage, in a terminal opened in this "code" folder:
rem     run_positive.bat 10          full run (10 = CPU cores), writes into results_v2
rem     run_positive.bat 10 test     quick test, writes into results_positive_test (results_v2 untouched)
rem Same tie rule and bandwidth grid as run_v2.bat.  Expected time on 10 cores: roughly 30-90 minutes.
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
if /I "%2"=="test" (
  set OUT=results_positive_test
  set QUICK=--quick
  if not exist results_positive_test mkdir results_positive_test
  copy /Y results_v2\gate_counts.csv results_positive_test\ >nul
  copy /Y results_v2\mds_cells.csv results_positive_test\ >nul
)
echo [%time%] 1/2 rank and effective dimension of the fidelity Gram matrices
python common_encodings\rank_check.py --out %OUT% --results %OUT% > %OUT%\log_rank.txt 2>&1 || goto :fail
echo [%time%] 2/2 positive control on engineered labels
python positive_controls\relabel_study.py --out %OUT% --n-jobs %NJ% %QUICK% > %OUT%\log_relabel.txt 2>&1 || goto :fail
echo [%time%] done. Results in %OUT%: rank_report.txt, rel_report.txt
goto :eof
:fail
echo FAILED - see the last log file in %OUT%
exit /b 1
