# Code index

Each script lies in the folder of its topic. `folders.py` lets the scripts import each other, so keep the folders together.

There are two starting points, given at the top of each script: from `results/` (analysis of saved results, `python ../code/FOLDER/NAME.py`) or from `code/` (new runs, `python FOLDER/NAME.py`).

## `shared/`

Definitions that all other scripts import: circuits, datasets, splits, tuning. Paper: Sections 3.1 and 3.2.

| Script | What it does |
|---|---|
| `datasets_cv.py` | Dataset registry and resampling design for the larger study. |
| `environment_report.py` | Write results/environment.txt: software versions and machine used (for the reproducibility table of the paper). |
| `extended_study.py` | Extended study on the paper's six datasets (same splits, seeds and preprocessing as gram_spread.py). |
| `foldtune.py` | Inner cross-validation with the feature reduction refitted inside every inner fold. |
| `gram_spread.py` | Re-run the main accuracy study (n = 4, six datasets, R = 20 paired repetitions) and record, for every tuned kernel, the spread of its training Gram matrix and the shots needed to resolve it. |
| `qkcommon.py` | Shared definitions for the QML paper revision scripts. |

## `common_encodings/`

Angle, IQP, ZZ and amplitude encodings against tuned classical models; gate counts, shots, qubits, data reduction. Paper: Table 2, Table 8, Figs. S1 and S2, Sections S3 and S4.

| Script | What it does |
|---|---|
| `amplitude_centred_check.py` | Is the low accuracy of amplitude encoding an artefact of non-negative inputs? |
| `cost_frontier.py` | Joint accuracy-vs-cost frontier for all tested kernels (Roadmap step 1). |
| `dataset_equivalence.py` | Equivalence to the tuned RBF kernel with datasets treated as a sample (companion to multi_dataset_study.py). |
| `device_reanalysis.py` | Re-analyse the stored device-replay cells with the correct variance-correction ratio (no simulation is run). |
| `fixed_bandwidth_study.py` | Fixed-bandwidth reference study: how much of a quantum-kernel result depends on tuning the bandwidth? |
| `gate_counts.py` | Two-qubit gate and circuit counts for every tested embedding (angle / IQP / ZZ), fidelity (compute-uncompute) and projected constructions. |
| `headroom_check.py` | Headroom: could any model gain accuracy on these datasets if the features were not reduced? |
| `highdim_check.py` | Higher-dimensional task: quantum kernels on all features, without the reduction to a few principal components. |
| `lever_table.py` | The loading bill and what each lever does to it (one factor at a time from the main-study baseline). |
| `loading_counts.py` | Two-qubit gate counts of EXACT amplitude loading (hypothesis H1) from independent toolchains. |
| `multi_dataset_study.py` | Larger study: all kernels on up to 16 datasets, N <= 500, repeated stratified 10-fold x 2 (20 resamples). |
| `noisy_tuning_check.py` | Bandwidth tuning on shot-noisy kernels: does tuning under finite shots change the accuracy-preserving picture? |
| `part1_bacc_compare.py` | Part 1 re-tuned by balanced accuracy: reproduction check and comparison report. |
| `power_analysis.py` | Power analysis for the equivalence margin delta = 0.02 BEFORE running a larger study. |
| `qubit_scaling_study.py` | Qubit-scaling study: does the equivalence to a tuned RBF kernel survive more qubits (4, 6, 8, 10, 12)? |
| `rank_centred.py` | Centred effective dimension of the main-study Gram matrices (companion to rank_check.py). |
| `rank_check.py` | Numerical rank of the fidelity Gram matrices (why Nystrom with a few landmarks can be exact at small n). |
| `reduction_study.py` | Dimension and sample reduction before amplitude loading (hypothesis H2, rebuilt). |
| `reduction_study_bacc.py` | The same, scored by balanced accuracy. |
| `review3_analyses.py` | Three reanalyses of existing result files (no new simulations). |
| `seed_check.py` | Does the main result depend on which 500 points were subsampled? |
| `shot_matched_bill.py` | Loading bill at an accuracy-preserving shot count. |
| `shots_device_study.py` | Finite-shot sampling and device-noise (replay) studies (finite-shot results and device-model replay of the paper). |
| `stationarity_study.py` | How far is each kernel from the stationary class (Genton 2001) at its tuned bandwidth and at s = 1? |
| `v2_analysis.py` | Revision analysis of the main study (reads the outputs of multi_dataset_study.py; computes nothing new on data). |

## `design_choices/`

Entangling layouts, dense and re-uploading encodings, feature reduction, PLS, Nystrom, surrogate tuning. Paper: Sections S3 and S4, Fig. S3.

| Script | What it does |
|---|---|
| `data_size_study.py` | More training data at a fixed loading budget, with the Nystrom approximation. |
| `dense_encoding_study.py` | Loading more information into the same 4 qubits: dense angle encoding (F) and data re-uploading (G). |
| `graph_device.py` | Device-model replay of graph-guided entanglement: does the entanglement graph, a pure cost lever in noise-free simulation, become an accuracy lever under device noise? |
| `graph_guided_study.py` | Graph-guided entanglement for the ZZ feature map: does the CHOICE of entangled feature pairs matter? |
| `pls_reupload_metrics.py` | Precision, recall, AUC and ROC curves for the PLS + re-uploading study, WITHOUT re-tuning. |
| `pls_reupload_study.py` | PLS + re-uploading: load the label-relevant directions (PLS) instead of the high-variance ones (PCA) into the re-uploading circuit G, at 4, 8 and 12 qubits; compare with the same circuit fed PCA features and with a classical RBF on the same features. |
| `reduction_methods_study.py` | Which reduction to four features loses least accuracy. |
| `reupload_scaling_study.py` | Re-uploading (G) at more qubits and more features, each compared with a classical RBF on the SAME features. |
| `surrogate_study.py` | Surrogate tuning (method) and Nystrom landmarks (lever): two ways to cut the number of loading-circuit executions. |

## `design_search/`

The joint search over circuits, features and kernels. Paper: Sections 3 and 4, Fig. 5.

| Script | What it does |
|---|---|
| `cost_first_search.py` | Main selection of version 2.4.0: every circuit with and without CZ gates, two-qubit gates counted first. |
| `expressibility_study.py` | Expressibility of the designs searched in results_pareto: does the loading-aware search prefer expressive circuits? |
| `paper_numbers.py` | Every number of the new text and tables, from results_projected and results_leakfix/lfo_refit. |
| `pareto_device.py` | Device-model replay for the designs selected by the loading-aware search (Part 2), with the method of the Part-1 replay (shots_device_study.py --part device). |
| `pareto_search.py` | Loading-aware design of quantum kernel classifiers as a multi-objective optimization problem. |
| `pareto_shots.py` | Finite shots and routed gate counts for the designs selected by the loading-aware search (results_pareto). |
| `projected_search.py` | Projected kernels in the joint design search (added after the referee report of 25 Dec 2026). |

## `positive_controls/`

Problems whose labels were made by a quantum kernel. Paper: Section 4 and the positive controls of the supplement.

| Script | What it does |
|---|---|
| `bandwidth_labels.py` | Does the surrogate result depend on the labelling bandwidth? |
| `dose_response.py` | Detection limit of the protocol: how small an advantage can it detect? |
| `finer_grid_check.py` | Does a finer bandwidth search recover the engineered advantage that the shared 12-point grid misses? |
| `noisy_control.py` | Noisy positive control: does an engineered quantum advantage survive device noise? |
| `pareto_control.py` | Positive control for the loading-aware search: if the labels contain a quantum advantage, does the search keep it, or does its preference for cheap (few-qubit, Nystroem) designs throw it away? |
| `rel_edge_check.py` | Sensitivity check for the positive control (post hoc, added after relabel_study.py showed the tuned RBF kernel at the upper edge s = 8 of the grid in up to 32% of cells): re-tune the RBF kernel, and the classical closed-form angle kernels, on the grid extended by s = 16, 32, 64, on exactly the same engineered labels and resamples, and compare the labelling kernel (tuned on the standard grid, read from rel_cells.csv) with this extended-grid RBF kernel. |
| `rel_surrogate.py` | Surrogate tuning where it matters: on the engineered labels of the positive control, where IQP and ZZ beat the RBF kernel. |
| `relabel_study.py` | Positive control: can the protocol detect a quantum-kernel advantage when the labels are built to contain one, and what does that advantage cost to load? |

## `entanglement_price/`

**Main result.** Corrected costs, the same circuits with and without CZ gates, the fixed design, the 12 new datasets, noise at full size. Paper: Section 4, Figs. 4 to 7.

| Script | What it does |
|---|---|
| `corrected_selection.py` | Selections with the corrected costs in the later experiments, and teacher features fitted on the training part only. |
| `corrected_selection_entangling_shots.py` | Shots needed by the best entangling fidelity design. |
| `corrected_selection_labels.py` | Teacher's features fitted without test points, and labels made from them. |
| `entanglement_price.py` | What entangling gates cost and what they add: the numbers of the main claim, computed from saved results only. |
| `extra_numbers_v12.py` | Numbers that are new in manuscript v12, computed from saved results only (no kernel is computed again). |
| `fair_costs.py` | Costs of version 2.4.0: circuits without CZ gates are priced per point, and compiled gates are counted. |
| `new_datasets.py` | Validation of the fixed design on 12 datasets that played no role in choosing it. |
| `noise_fullsize.py` | Fixed design (projected kernel, one block, no CZ gates, up to 12 qubits) under the device noise models at the full training size of the search, 14 datasets x 20 splits. |
| `review_checks.py` | Extra statistics on saved cells (no kernel is computed): main tests with datasets as the unit, Holm correction, a hierarchical estimate, cheaper quantum baselines, and the device table on common pairs. |

## `finite_shots/`

The gain of the CZ gates at finite shots, why it is lost, matrix repair, class weights. Paper: Fig. 3, Sections S9 to S11.

| Script | What it does |
|---|---|
| `cz_mechanism.py` | Why does the accuracy gain of the CZ gates disappear at finite shots? |
| `equal_shots.py` | The same circuits with and without CZ gates at the same number of shots. |
| `equal_shots_analyse.py` | Summary of the output of equal_shots.py. |
| `noise_structure.py` | Why does point-by-point noise cost less accuracy than pair-by-pair noise? |
| `v17_checks.py` | Matrix repair, class weights and a description of the exact kernels. |
| `v17_checks_repair.py` | Matrix repair in the shot test and in the noise-structure test. |
| `gain_by_dataset.py` | Data file of Fig. 3, from the saved runs of equal_shots.py. |

## `fixed_bandwidth/`

One bandwidth fixed in advance. Paper: Fig. 8, Section S8.

| Script | What it does |
|---|---|
| `beta_confirm.py` | Confirmation run: load the training data once at s = 0.5 and tune only beta and C, on datasets not used before. |
| `beta_tuning.py` | Load the training data once and tune only the kernel width beta, against tuning the bandwidth s (28 Dec 2026). |

## `hardware/`

Scripts for a real IBM Quantum device. **Not used in the paper**, which rests on simulation only.

| Script | What it does |
|---|---|
| `hw_randomness_analysis.py` | Analyse the raw shot data from hw_snapshot.py. |
| `hw_snapshot.py` | Hardware snapshot: (1) live calibration of a real IBM backend, (2) raw shot data from kernel circuits. |
| `ibm_hardware_check.py` | Small real-hardware check of the design selected by the loading-aware search (IBM Quantum). |

## `figures/`

All figures of the paper, drawn by matplotlib from the result files. Paper: all figures.

| Script | What it does |
|---|---|
| `make_figures_v12.py` | Figures of manuscript v12. |
| `make_figures_v15.py` | Figures of the version that answers the pre-submission review. |
| `make_figures_v19.py` | Figures 1 to 8 and S1 to S3 in the format that IOP Publishing asks for. |
| `make_figures_v21.py` | Figures 1 to 8 and S1 to S3 as printed. |
| `make_paper_figures.py` | All figures of the paper, version 2.4.0. |

## `figures/earlier/`

Figures and tables of earlier versions.

| Script | What it does |
|---|---|
| `make_figures.py` | Figures of the first version. |
| `make_figures_final.py` | Figures of version 2.1.0. |
| `make_figures_onestudy.py` | Figures of version 2.0.0. |
| `make_figures_projected.py` | The same for version 2.3.0. |
| `make_online_resources.py` | Write the Online Resources (electronic supplementary material) of the paper from the result files. |
| `make_part2_figures.py` | Figures of the design search, first version. |
| `make_part2_figures_lfo.py` | The same for version 2.1.0. |
| `make_part2_figures_onestudy.py` | The same for version 2.0.0. |
| `make_part2_figures_refit.py` | The same for version 2.2.0. |
| `make_tables.py` | LaTeX tables for the paper, generated from the result files (nothing is typed in by hand). |

## `run/`

Long runs: one Windows .bat file, or .py launcher, for each study.

| Script | What it does |
|---|---|
| `run_leakfix.py` | Overnight run after the pre-submission review (23 Dec 2026): removes the label leak from model selection and adds the circuits without CZ gates to the design search. |
| `run_lfo.py` | Leak fix only (24 Dec 2026): replays of the v9 design space without the circuits that have no CZ gates. |
| `run_onestudy.py` | Overnight rerun that makes the whole paper one study: every model selected by BALANCED accuracy, all 20 datasets wherever 4 features suffice, the 14 datasets with >= 8 features wherever a design needs more. |
| `run_projected.py` | Projected kernels in the joint search: runs every step of projected_search.py (see its header for the design). |

The `.bat` files ran the studies on a Windows laptop, for example `run\run_cz_mechanism.bat 8` for 8 processes. They write to `code/results_*` and expect the results of earlier steps there; copy those from `results/` first. On Linux or macOS, set the variables of the file and run its `python` lines from `code/`.

| Launcher | Runs |
|---|---|
| `run_beta_confirm.bat` | `beta_confirm` |
| `run_beta_tuning.bat` | `beta_tuning` |
| `run_cz_mechanism.bat` | `cz_mechanism` |
| `run_expressibility.bat` | `expressibility_study` |
| `run_leakfix.bat` | `run_leakfix` |
| `run_lfo.bat` | `run_lfo` |
| `run_lfo_refit.bat` | `run_lfo` |
| `run_modalities.bat` | `multi_dataset_study`, `pareto_search` |
| `run_newdata.bat` | `new_datasets` |
| `run_noise_structure.bat` | `noise_structure` |
| `run_noisy_control.bat` | `noisy_control` |
| `run_onestudy.bat` | `run_onestudy` |
| `run_pareto.bat` | `pareto_search` |
| `run_pareto_control.bat` | `pareto_control` |
| `run_pareto_device.bat` | `pareto_device` |
| `run_pareto_device_bc.bat` | `pareto_device` |
| `run_pareto_shots.bat` | `pareto_shots` |
| `run_part1_bacc.bat` | `multi_dataset_study`, `part1_bacc_compare` |
| `run_projected.bat` | `run_projected` |
| `run_shots_20.bat` | `shots_device_study`, `shot_matched_bill` |
| `run_teacher_control.bat` | `pareto_control`, `noisy_control` |
| `run_v2.bat` | `qkcommon`, `environment_report`, `gate_counts`, `loading_counts`, `multi_dataset_study`, `fixed_bandwidth_study`, `qubit_scaling_study`, `reduction_study`, `shots_device_study`, `device_reanalysis`, `cost_frontier`, `v2_analysis`, `make_online_resources`, `make_figures`, `make_tables` |
| `earlier/rerun_outputs.bat` | `surrogate_study`, `lever_table`, `v2_analysis`, `make_online_resources`, `make_figures`, `make_tables` |
| `earlier/run_all.bat` | `qkcommon`, `environment_report`, `gate_counts`, `loading_counts`, `gram_spread`, `multi_dataset_study`, `fixed_bandwidth_study`, `qubit_scaling_study`, `reduction_study`, `shots_device_study`, `device_reanalysis`, `cost_frontier`, `make_figures`, `make_tables` |
| `earlier/run_amp.bat` | `amplitude_centred_check` |
| `earlier/run_bwl.bat` | `bandwidth_labels` |
| `earlier/run_dense.bat` | `dense_encoding_study` |
| `earlier/run_edge.bat` | `rel_edge_check` |
| `earlier/run_finer.bat` | `finer_grid_check` |
| `earlier/run_graph_device.bat` | `graph_device` |
| `earlier/run_graph_guided.bat` | `graph_guided_study` |
| `earlier/run_ibm_check.bat` | `ibm_hardware_check` |
| `earlier/run_levers.bat` | `stationarity_study`, `surrogate_study`, `lever_table` |
| `earlier/run_levers12.bat` | `reduction_methods_study`, `data_size_study` |
| `earlier/run_major.bat` | `relabel_study`, `rel_edge_check`, `rel_surrogate`, `dose_response`, `rank_check`, `stationarity_study`, `surrogate_study`, `lever_table` |
| `earlier/run_pls_metrics.bat` | `pls_reupload_metrics` |
| `earlier/run_pls_reupload.bat` | `pls_reupload_study` |
| `earlier/run_positive.bat` | `rank_check`, `relabel_study` |
| `earlier/run_reupload.bat` | `reupload_scaling_study` |
| `earlier/run_review3.bat` | `headroom_check`, `noisy_tuning_check`, `finer_grid_check` |
| `earlier/run_review3b.bat` | `seed_check`, `highdim_check` |
| `earlier/run_shots_check.bat` | `shots_device_study` |
| `earlier/run_shots_fine.bat` | `shots_device_study`, `shot_matched_bill` |
| `earlier/run_update.bat` | `multi_dataset_study`, `shots_device_study`, `cost_frontier`, `make_figures` |
| `earlier/run_v2_test.bat` | `qkcommon`, `multi_dataset_study`, `fixed_bandwidth_study`, `qubit_scaling_study`, `v2_analysis` |

`run/earlier/` holds the launchers of the first versions of the study. `run_onestudy.bat` replaced most of them.

## `later_checks/`

Checks added after the main results were known (Section S9). See the README there.

## `plans/`

Plans written before the runs that they describe.

| Plan | Script |
|---|---|
| `PLAN_beta_confirm.md` | `fixed_bandwidth/beta_confirm.py` |
| `PLAN_beta_tuning.md` | `fixed_bandwidth/beta_tuning.py` |
| `PLAN_corrected_selection.md` | `entanglement_price/corrected_selection*.py` |
| `PLAN_cz_mechanism.md` | `finite_shots/cz_mechanism.py` |
| `PLAN_equal_shots.md` | `finite_shots/equal_shots.py` |
| `PLAN_noise_structure.md` | `finite_shots/noise_structure.py` |
| `PLAN_v17_checks.md` | `finite_shots/v17_checks*.py` |
