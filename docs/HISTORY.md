# How the study grew: versions 2.1.0 to 2.4.0

This was part of the README of the earlier versions. File paths are those of the present folders. Commands that name no folder run from `code/`.

## Version 2.1.0: correction of label leakage in model selection

In version 2.0.0, partial least squares (PLS) and mutual-information feature selection were fitted on the whole outer training part before the inner cross-validation split it. The labels of each inner validation fold therefore influenced the features on which designs were selected. The outer test scores were not affected, but the selected designs, and every result built on them, were.

Version 2.1.0 refits both reductions inside every inner fold (`foldtune.py`, and the `infold` path of `pareto_search.py`). It also adds the circuits without CZ gates (product states, no two-qubit gates) as a separate comparison in the design search. The paper reports the corrected results in `results/results_leakfix/`:

- `search_part`, `search`: corrected design search, with the circuits without CZ gates included (comparison);
- `lfo/search`, `lfo/control_teacher`, `lfo/control_huang`: the main corrected search and positive controls, without the circuits without CZ gates (the design space of version 2.0.0);
- `lfo/shots`, `lfo/device`, `lfo/noisy_teacher`, `lfo/noisy_huang`: finite shots, device noise and noisy positive controls for these designs;
- `reduce`, `pls`: feature-reduction and PLS studies with the reductions refitted inside every fold.

The results of version 2.0.0 are kept for comparison, and every command of version 2.0.0 still works.

One exception remains: the study of entangling layouts (`graph_guided_study.py`, `graph_device.py`) selects its eight features by mutual information once on each training part, before the inner folds. Every layout receives the same features and only the bandwidth and C are tuned on them, so the comparison between layouts and the outer test scores are not affected. The paper states this exception.

## Version 2.2.0: loading cost of PLS designs

Refitting PLS inside every inner fold gives each fold its own features, so a PLS design must evaluate its kernel entries anew in each fold (about three times as many circuits). Version 2.2.0 counts these circuits (`QK_REFIT_COST=1` with `--reselect`, function `refit_cost` in `pareto_search.py`) and selects the designs again from the saved results, with no new search. `run_lfo_refit.bat` replays finite shots, device noise and the noisy positive controls for the re-selected designs. The paper reports these results as the search restricted to fidelity kernels, in `results/results_leakfix/lfo_refit/`. The comparison that also allows circuits without CZ gates is in `lfo_refit/search_nocz/`, with its command in the README there.

## Version 2.3.0: projected kernels in the joint search

Up to version 2.2.0 the joint search chose only between exact fidelity kernels and their Nyström approximation. Version 2.3.0 adds the projected kernel as a third construction. This search was the main result of the paper up to version 2.3.0; see version 2.4.0 for the current one.

- `code/design_search/projected_search.py` holds every step, and `run_projected.bat 8` runs them (about two hours on a laptop). It reads `results_leakfix/lfo_refit` and writes only to `results_projected`.
- Cost of a projected kernel: three circuits per point and bandwidth (one per measurement basis), each with one embedding. PLS designs also pay for refitting in every inner fold.
- For circuits with one block, the projected kernel has a closed classical formula. The script uses it, and `python design_search/projected_search.py selftest` checks it against state simulation.
- Successive halving is counted again with the PLS refitting cost included in its first stage. This lowers the saving of the fidelity-only search from the 52% given with version 2.2.0 to 47%; for the full search it is 39%.

Results in `results/results_projected/`:

| Folder | Content |
|---|---|
| `search`, `joint` | projected-kernel candidates, and the selection over all constructions (main result) |
| `joint_nocz` | the same with circuits without CZ gates included |
| `shots` | selected designs under finite shots |
| `device` | selected designs and an RBF reference under device noise |
| `control_teacher`, `control_huang` (and `_joint`) | positive controls, with an RBF kernel on the teacher's features |
| `noisy_teacher`, `noisy_huang` | positive controls under device noise |
| `SUMMARY.txt` | all reports in one file |

To print the numbers of the paper for these results and to draw Figs 5 and 6 from the saved files, without new computing:

```
cd results
python ../code/design_search/paper_numbers.py results_projected
python ../code/figures/earlier/make_figures_projected.py ../figures_projected results_projected
```

## Added to version 2.4.0 before release (29 December 2026)

- **Fixed bandwidth.** `code/fixed_bandwidth/beta_tuning.py` (first test, s = 0.25, which failed) and `code/fixed_bandwidth/beta_confirm.py` (confirmation at s = 0.5 on 15 unused datasets), with the plans written before each run (`code/plans/PLAN_beta_tuning.md`, `code/plans/PLAN_beta_confirm.md`) and results in `results/results_beta_tuning/` and `results/results_beta_confirm/`.
- **Paired comparison at finite shots.** `code/finite_shots/equal_shots.py`, `code/finite_shots/equal_shots_analyse.py`, `code/plans/PLAN_equal_shots.md`, results in `results/results_equal_shots/`. It reads the saved designs and downloads the datasets; paths are set by environment variables named at the top of the script.
- **Numbers and figures of the shortened paper.** `code/entanglement_price/extra_numbers_v12.py` and `code/figures/make_figures_v12.py`.

## Version 2.4.0: the price of entanglement

The main result of the paper: over 26 datasets, a chain of CZ gates multiplies the gates of a tuned exact fidelity kernel by 314 (95% interval 269 to 366, one circuit per pair of points) and raises its balanced accuracy by 0.9 points (0.5 to 1.3). For the projected kernel no gain was detected.

Costs are counted as follows. The fidelity kernel of a circuit without CZ gates follows from single-qubit measurements, so it is priced at three circuits per point and bandwidth, not at one circuit per pair. Gates are counted after compilation, basis changes included. These corrections were applied to the saved results; no kernel was computed again.

```
cd results
python ../code/entanglement_price/fair_costs.py compile       # compiled gates of every circuit (needs Qiskit)
python ../code/entanglement_price/fair_costs.py select        # corrected costs and selection, 14 datasets
python ../code/entanglement_price/fair_costs.py new           # the same for the 12 new datasets
python ../code/entanglement_price/entanglement_price.py       # paired comparison with and without CZ gates
```

Output: `results/results_faircost/`. Files in `results_costfirst/`, `results_review/` and `results_newdata/SUMMARY.txt` use the earlier costs, which charged every pair of points also without CZ gates. Their accuracies are unchanged, their savings (142 and 187 times) are replaced by the ones in `results_faircost/`.

### Circuits without CZ gates in the main search, and a fixed design

No kernel of the design search is recomputed. Version 2.4.0 selects again from the saved results of version 2.3.0 and adds the tests that the new selection needs.

- Circuits without CZ gates are now part of the main search. Designs are ranked by two-qubit gates first and by all gates second. In 82% of the splits the selected design has no CZ gates.
- A fixed design (projected kernel, one block, PCA, no CZ gates, up to 12 qubits) is compared with the search. It is as accurate as the best entangling exact fidelity design with 269 times fewer gates (corrected costs). Against the best exact fidelity design of any circuit the mean ratio is 23, because that design has no CZ gates in 45% of the splits and then costs the same. The twelve fixed rules were written down after the search results were known.
- The saving is split into its parts. Replacing the exact fidelity kernel by the projected kernel of the same circuit saves 107 times the gates on its own, about N/3 for N training points. The 73 times of version 2.3.0 (circuits with CZ gates only) is reported as a detail.
- The positive controls are selected in the same way, and repeated with the features from which the labels were built.
- Finite shots and device noise are run for the new designs. Circuits without CZ gates are simulated under noise in groups of four qubits, which is exact because these circuits never couple two qubits.

Everything is in `code/design_search/cost_first_search.py` and `results/results_costfirst/`. Run it from `results/`:

```
cd results
python ../code/design_search/cost_first_search.py select          # selection, savings, fixed rules (seconds)
python ../code/design_search/cost_first_search.py control         # positive controls (seconds)
python ../code/design_search/cost_first_search.py features        # controls with the features behind the labels (minutes)
python ../code/design_search/cost_first_search.py shots           # finite shots (minutes)
python ../code/design_search/cost_first_search.py device          # noise models (about half an hour on 4 cores)
python ../code/design_search/cost_first_search.py selftest        # check of the noise simulation in groups of qubits
python ../code/figures/make_paper_figures.py ../figures     # all figures of the paper
```

| File | Content |
|---|---|
| `report.txt`, `selected.csv` | selected designs, accuracy, savings, margins, fixed rules |
| `control_report.txt`, `control_selected.csv` | positive controls with the new selection |
| `features_report.txt`, `features_cells.csv` | positive controls with the features behind the labels |
| `shots_report.txt`, `shots_cells.csv` | finite shots |
| `device_report.txt`, `device_cells.csv` | noise models, natural labels and G(4,1) labels |

These runs used Qiskit 2.6.3, Qiskit Aer 0.18.4 and scikit-learn 1.10.0 on Linux. The exact cells reproduce the saved results of the search.

## Settings of the runs

All experiments select models by **balanced accuracy** with one shared tuning grid. The .bat files set the required environment variables:

```
QK_METRIC=bacc   QK_TIE=middle   QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
```

On Linux or macOS, export these three variables and run the `python` lines of the .bat files.

## Which script produced which result

| Paper part | Runner | Result folder |
|---|---|---|
| Main comparison of fixed encodings (16 benchmark datasets) | `run_part1_bacc.bat` | `results_part1_bacc` |
| Main comparison on medical images and time series; design search on them | `run_modalities.bat` | `results_modalities_main`, `results_modalities_pareto` |
| Finite-shot study and loading cost of fixed encodings (20 datasets) | `run_shots_20.bat` | `results_shots_20` (gate counts in `results_v2`) |
| Kernel diagnostics, fixed bandwidth, amplitude check, qubit sweep, design choices (graph layouts, dense and re-uploading encodings, reductions, PLS), Nyström at fixed cost, graph layouts under noise | `run_onestudy.bat` | `results_onestudy/*` |
| Data reduction before amplitude loading; surrogate tuning | `reduction_study_bacc.py`, `surrogate_study.py` (see `results_onestudy/reduction_amp`, `results_onestudy/surrogate`) | `results_onestudy/reduction_amp`, `results_onestudy/surrogate` |
| Joint loading-aware search (10 benchmark datasets) | `run_pareto.bat` | `results_pareto` |
| Selected designs under finite shots | `run_pareto_shots.bat` | `results_pareto_shots` |
| Selected designs under device noise | `run_pareto_device.bat`, `run_pareto_device_bc.bat` | `results_pareto_device`, `results_pareto_device_bc` |
| Positive controls (teacher–student), noise-free and under noise | `run_teacher_control.bat` | `results_pareto_control_teacher`, `results_noisy_control_teacher` |
| Expressibility of the searched designs | `run_expressibility.bat` | `results_expressibility` |
| **v2.1.0** Corrected search, positive controls, reduction and PLS studies | `run_leakfix.bat` | `results_leakfix/*` |
| **v2.1.0** Leak-fix-only selection (`QK_DROP_NOCZ=1`, `--reselect`) and its shots, device and noisy controls | `run_lfo.bat` | `results_leakfix/lfo/*` |
| **v2.2.0** Same selection with the PLS refitting cost counted (`QK_REFIT_COST=1`); the fidelity-only search of the paper | `run_lfo_refit.bat` | `results_leakfix/lfo_refit/*` |
| **v2.3.0** Joint search with projected kernels, its shots, device noise and positive controls | `run_projected.bat` | `results_projected/*` |
| **v2.4.0** Selection with and without CZ gates, fixed design, their shots, device noise and positive controls | `cost_first_search.py` | `results_costfirst/*` |
| **v2.4.0** The same tests with the corrected costs, and teacher's features without test points | `corrected_selection.py`, `corrected_selection_labels.py` | `results_corrected_selection/*` |
| **v2.4.0** Other matrix repairs, class weights, description of the exact kernels | `v17_checks.py`, `v17_checks_repair.py` | `results_v17_checks/*` |

`run_onestudy.bat 8` first runs every step in a quick mode on two datasets, stops if any step fails, and then runs the full study (about 7 hours on an 8-core laptop). Finished steps are skipped when it is started again. `results_onestudy/SUMMARY.txt` lists the status of every step.

Figures: `make_figures_v21.py` draws the figures as printed (run it from the results folder: `python ../code/figures/make_figures_v21.py ../figures`). It builds on `make_paper_figures.py`, which draws every figure of the earlier version, the diagrams included, from the saved results and from the circuits in the code. Older versions are kept (`make_figures_final.py` draws the earlier loading-cost figure; `make_figures_projected.py` draws the v2.3.0 version, `make_part2_figures_refit.py` draws the v2.2.0 version and `make_part2_figures_lfo.py` the v2.1.0 version). The version 2.0.0 figure scripts `make_figures_onestudy.py` and `make_part2_figures_onestudy.py` are kept.

New options of `pareto_search.py`: `QK_METHODS` (reductions searched), `QK_RECOMPUTE` (recompute only these reductions), `QK_ADD_NOCZ` (add circuits without CZ gates), `QK_DROP_NOCZ` (leave them out when re-selecting), `QK_REFIT_COST` (count the PLS refitting circuits when re-selecting), `QK_COST` (`all` or `2q`, the cost used for ranking) and `--reselect` (select again from saved result files without new computing).

## Checks added after review (version 2.4.0)

Run from `results/`:

```
python ../code/entanglement_price/noise_fullsize.py selftest    # exact one-qubit noise channel against Qiskit Aer
python ../code/entanglement_price/noise_fullsize.py run         # fixed design under noise, 14 datasets, 20 splits, up to 450 training points
python ../code/entanglement_price/review_checks.py              # tests with datasets as units, savings against other references, widths
```

`code/run/run_newdata.bat` tests the fixed design on 12 datasets that were not used before. The datasets, the design and the comparisons are written at the top of `code/entanglement_price/new_datasets.py` and were fixed before the run. Output: `results_newdata/` (`SUMMARY.txt`, `cells.csv`, `selected.csv`, `beta_cells.csv`). The size check of the dataset segment was corrected after the first start, before any result was seen.

## Gates or estimator (version 2.4.0)

Why the gain of the CZ gates is lost at finite shots (Section S10 of the supplement). Run from `code/`, about one hour and 80 minutes with 8 processes on a laptop:

```
python finite_shots/cz_mechanism.py all --jobs 8 --old ../results/results_projected/joint_nocz/ps_cells.csv --new ../results/results_newdata/cells.csv
python finite_shots/noise_structure.py all --jobs 8 --old ../results/results_projected/joint_nocz/ps_cells.csv --new ../results/results_newdata/cells.csv
```

The `.bat` files expect the two input folders inside `code/`, where the original runs wrote them. The plans are `PLAN_cz_mechanism.md` and `PLAN_noise_structure.md`. The scripts write to `code/results_cz_mechanism/` and `code/results_noise_structure/`; the saved results are in `results/`. For the robustness tables run `python ../code/later_checks/robustness_cz_mechanism.py` and `robustness_noise_structure.py` from `results/`.

