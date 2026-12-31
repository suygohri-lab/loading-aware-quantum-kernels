@echo off
rem ===========================================================================================
rem Revision run (v2).  Usage, in a terminal opened in this "code" folder:   run_v2.bat 10
rem (10 = CPU cores to use; your laptop has 12 logical CPUs, so 10 leaves two free.)
rem
rem Writes everything into results_v2 - the original "results" folder is NOT touched.
rem Changes against the original run (approved 2026-10-29):
rem   1. Tie-break of the CV grid search: "middle" (tied candidate closest to the grid centre)
rem      instead of "first" (smallest s and C).
rem   2. Bandwidth grid widened from s <= 2 to s <= 8 (adds 4 and 8) for every tuned kernel.
rem   3. Extra classical baselines in the main study and qubit sweep: kNN, gradient boosting,
rem      random forest, MLP (same 3-fold CV, same features as the kernels).
rem   4. Diagnostics: geometric difference, CKA and kernel-target alignment (mds_geometry.csv) and
rem      shots per circuit computed on the same 16-dataset cells (mds_shots.csv), which the cost
rem      frontier now uses instead of the old six-dataset run.
rem   5. Qubit sweep on every dataset with enough features, 2 repeats (20 resamples) instead of 1.
rem   6. v2_analysis.py: per-dataset equivalence, comparison with the other classical baselines.
rem Expected time on 10 cores: roughly 5 to 9 hours (qubit sweep and device replay dominate).
rem ===========================================================================================
setlocal
cd /d "%~dp0.."
set PYTHONPATH=shared
set NJ=%1
if "%NJ%"=="" set NJ=6
set OUT=results_v2
set QK_TIE=middle
set QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
set QS_DATASETS=moons circles breast_cancer iris wine digits38 digits17 digits49 ionosphere sonar banknote pima blood haberman ilpd spambase
if not exist %OUT% mkdir %OUT%
echo tie rule = %QK_TIE% > %OUT%\design_v2.txt
echo s grid   = %QK_S_GRID% >> %OUT%\design_v2.txt
echo cores    = %NJ% >> %OUT%\design_v2.txt
echo started  = %date% %time% >> %OUT%\design_v2.txt

echo [%time%] 0/14 self test
python shared\qkcommon.py --selftest > %OUT%\log_selftest.txt 2>&1 || goto :fail
echo [%time%] 1/14 environment report
python shared\environment_report.py --out %OUT% > %OUT%\log_env.txt 2>&1 || goto :fail
echo [%time%] 2/14 gate counts
python common_encodings\gate_counts.py --out %OUT% > %OUT%\log_gate_counts.txt 2>&1 || goto :fail
echo [%time%] 3/14 amplitude loading counts (H1)
python common_encodings\loading_counts.py --out %OUT% > %OUT%\log_loading.txt 2>&1 || goto :fail
echo [%time%] 4/14 main 16-dataset study (+ extra baselines, geometry, shots)
python common_encodings\multi_dataset_study.py --out %OUT% --n-jobs %NJ% --extra-baselines --diagnostics > %OUT%\log_multi_dataset.txt 2>&1 || goto :fail
echo [%time%] 5/14 fixed-bandwidth reference
python common_encodings\fixed_bandwidth_study.py --out %OUT% --n-jobs %NJ% > %OUT%\log_fixed_bandwidth.txt 2>&1 || goto :fail
echo [%time%] 6/14 qubit scaling, all datasets with enough features, 2 repeats (longest step)
python common_encodings\qubit_scaling_study.py --out %OUT% --n-jobs %NJ% --repeats 2 --extra-baselines --datasets %QS_DATASETS% > %OUT%\log_qubit_scaling.txt 2>&1 || goto :fail
echo [%time%] 7/14 reduction before loading (H2)
python common_encodings\reduction_study.py --out %OUT% --n-jobs %NJ% --latent > %OUT%\log_reduction.txt 2>&1 || goto :fail
echo [%time%] 8/14 finite shots and device replay (H3)
python common_encodings\shots_device_study.py --out %OUT% --part both --R 10 --R-device 10 --n-jobs %NJ% > %OUT%\log_shots_device.txt 2>&1 || goto :fail
echo [%time%] 9/14 device re-analysis
python common_encodings\device_reanalysis.py --out %OUT% > %OUT%\log_device_reanalysis.txt 2>&1 || goto :fail
echo [%time%] 10/14 cost frontier (shots and accuracy from the same 16-dataset run)
python common_encodings\cost_frontier.py --results %OUT% --acc-source mds --shots-file mds_shots.csv > %OUT%\log_frontier.txt 2>&1 || goto :fail
echo [%time%] 11/14 revision analysis (per-dataset equivalence, other baselines, geometry)
python common_encodings\v2_analysis.py --results %OUT% > %OUT%\log_v2_analysis.txt 2>&1 || goto :fail
echo [%time%] 11b/14 online resources
python figures\earlier\make_online_resources.py --results %OUT% --out ..\paper\online_resources > %OUT%\log_online_resources.txt 2>&1 || goto :fail
echo [%time%] 12/14 figures
python figures\earlier\make_figures.py --results %OUT% --out %OUT%\figs > %OUT%\log_figures.txt 2>&1 || goto :fail
echo [%time%] 13/14 tables
python figures\earlier\make_tables.py --results %OUT% --out %OUT%\tables > %OUT%\log_tables.txt 2>&1 || goto :fail
echo finished = %date% %time% >> %OUT%\design_v2.txt
echo [%time%] 14/14 ALL DONE. Tell Claude; the results are in %OUT%.
goto :eof

:fail
echo [%time%] A STEP FAILED - open the newest %OUT%\log_*.txt and send it to Claude.
exit /b 1
