@echo off
rem ===========================================================================================
rem Revision runs for the reviewer's major issues M1-M6 (2026-11-01).
rem   M2  positive control also at n = 4 (relabel_study.py; n = 6 and 8 reproduce the earlier run exactly)
rem       and its extended-grid check (rel_edge_check.py)
rem   M1  surrogate tuning on the engineered labels (rel_surrogate.py)
rem   M3  detection limit by label flips (dose_response.py)
rem   M4  effective dimension at s = 1 on the same training blocks (rank_check.py)
rem   M6  Spearman correlations to a CSV (stationarity_study.py); kappa^2 and circuits at the reference
rem       size of the bill (surrogate_study.py --analyse-only, recomputes no kernel)
rem   then the lever table.
rem Usage, in a terminal opened in this "code" folder:
rem     run_major.bat 10          full run, writes into results_v2 (old positive-control files are backed up first)
rem     run_major.bat 10 test     quick test, writes into results_major_test
rem Expected time on 10 cores: about 60-90 minutes.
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
set SMALL=
set MAXR=
if /I "%2"=="test" (
  set OUT=results_major_test
  set QUICK=--quick
  set SMALL=--folds 3 --repeats 1
  set MAXR=--max-resamples 2
  if not exist results_major_test mkdir results_major_test
  for %%f in (mds_cells.csv sur_cells.csv gate_counts.csv frontier.csv fb_gain.csv shots_summary.csv v2_reduction_pooled.csv design_v2.txt circuits_per_gram.csv) do copy /Y results_v2\%%f results_major_test\ >nul
) else (
  if not exist results_v2\backup_before_major mkdir results_v2\backup_before_major
  for %%f in (rel_cells.csv rel_paired.csv rel_labels.csv rel_geometry.csv rel_report.txt rel_edge_cells.csv rel_edge_paired.csv rel_edge_report.txt rank_data.csv rank_report.txt sur_report.txt) do if exist results_v2\%%f copy /Y results_v2\%%f results_v2\backup_before_major\ >nul
)
echo [%time%] 1/8 positive control, n = 4, 6, 8
python positive_controls\relabel_study.py --out %OUT% --n-jobs %NJ% %QUICK% > %OUT%\log_relabel.txt 2>&1 || goto :fail
echo [%time%] 2/8 extended-grid check of the positive control
python positive_controls\rel_edge_check.py --out %OUT% --n-jobs %NJ% %SMALL% > %OUT%\log_rel_edge.txt 2>&1 || goto :fail
echo [%time%] 3/8 surrogate tuning on the engineered labels
python positive_controls\rel_surrogate.py --out %OUT% --n-jobs %NJ% %SMALL% > %OUT%\log_rel_surrogate.txt 2>&1 || goto :fail
echo [%time%] 4/8 detection limit (label flips)
python positive_controls\dose_response.py --out %OUT% --n-jobs %NJ% %QUICK% > %OUT%\log_dose.txt 2>&1 || goto :fail
echo [%time%] 5/8 rank and effective dimension (tuned s and s = 1 on the same data)
python common_encodings\rank_check.py --out %OUT% --results %OUT% > %OUT%\log_rank.txt 2>&1 || goto :fail
echo [%time%] 6/8 stationarity (correlations to CSV)
python common_encodings\stationarity_study.py --results %OUT% --out %OUT% %MAXR% > %OUT%\log_stationarity.txt 2>&1 || goto :fail
echo [%time%] 7/8 surrogate statistics, kappa, circuits at the reference size
python design_choices\surrogate_study.py --out %OUT% --analyse-only > %OUT%\log_surrogate_analyse.txt 2>&1 || goto :fail
echo [%time%] 8/8 lever table
python common_encodings\lever_table.py --results %OUT% > %OUT%\log_lever_table.txt 2>&1 || goto :fail
echo [%time%] done. Reports in %OUT%: rel_report, rel_edge_report, relsur_report, dose_report, rank_report, stat_report, sur_report, lever_report
goto :eof
:fail
echo FAILED - see the last log file in %OUT%
exit /b 1
