# Code changes for the revision (v2), 2026-10-29

All changes are switched off by default: with QK_TIE and QK_S_GRID unset, every script gives exactly the
original numbers (checked: multi_dataset_study.py --quick, identical mds_cells.csv). run_v2.bat switches them on.

| File | Change |
|------|--------|
| gram_spread.py | `tune()` gets a tie-break rule: `first` (original: smallest s and C win ties) or `middle` (tied candidate closest to the grid centre). Read from the environment variable QK_TIE so every script and every parallel worker uses the same rule. |
| extended_study.py | `S_WIDE` (the bandwidth grid used by all studies) can be overridden by QK_S_GRID; run_v2.bat sets 0.002 ... 8 (12 values). |
| multi_dataset_study.py | Random forest added to `--extra-baselines` (kNN, gradient boosting, MLP were already there). New `--diagnostics`: writes mds_geometry.csv (geometric difference g(K_RBF \|\| K_Q) and reverse at three ridge values, CKA to the tuned RBF, kernel-target alignment) and mds_shots.csv (shots per circuit by the gram_spread.py rules, on the first 100 training points of each of the 320 cells). Report header records tie rule and grid. |
| qubit_scaling_study.py | `--extra-baselines` flag; report header records tie rule and grid. run_v2.bat passes all 16 datasets (those with fewer features than n are skipped automatically) and 2 repeats. |
| cost_frontier.py | `--paper-supplement` only needed for `--acc-source paper`; new `--shots-file` (run_v2.bat uses mds_shots.csv, so accuracy and shots come from the same 16-dataset cells). |
| v2_analysis.py | New. Per-dataset equivalence to the tuned RBF, quantum kernels vs the other classical baselines, geometry summary. Reads existing outputs only. |
| make_tables.py | Grid-edge caption reads the grid and cell count from the data; frontier caption states where the shots come from. |
| make_figures.py | Labels for the new baselines. |
| requirements.txt | pennylane added (needed by loading_counts.py). |
| run_v2.bat, run_v2_test.bat | New run scripts; output goes to results_v2 (original results untouched). |

Not changed: qkcommon.py, datasets_cv.py, fixed_bandwidth_study.py, reduction_study.py, shots_device_study.py,
device_reanalysis.py, gate_counts.py, loading_counts.py. gram_spread.py's own six-dataset study is no longer needed
for the paper (the frontier now uses mds_shots.csv) but still works.
