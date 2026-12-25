# Loading-Aware Design of Quantum Kernels

Code and result files for the paper

> Suyash and Shilpa. *Loading-Aware Design of Quantum Kernels: Minimising Data-Loading Cost at Near-Optimal Accuracy.* Submitted to *Quantum Machine Intelligence* (2026).

The study treats the design of a quantum kernel as an optimisation problem: minimise the loading cost of a tuned model (two-qubit gates executed over all bandwidths tried, all circuits of the kernel matrix and all shots) subject to a balanced accuracy within a small margin of the most accurate design. It compares angle, IQP, ZZ, amplitude and re-uploading encodings with tuned classical models on 20 datasets (tabular data, medical images and time series), searches the design space jointly, tests the selected designs under finite shots and the noise models of three IBM Quantum processors, and checks the method with positive controls.

Everything is exact statevector or density-matrix **simulation**. No quantum hardware or IBM account is needed. Every number in the paper is read from the files in `results/`.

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

Up to version 2.2.0 the joint search chose only between exact fidelity kernels and their Nyström approximation. Version 2.3.0 adds the projected kernel as a third construction. This search is the main result of the paper; the search restricted to fidelity kernels (`lfo_refit`) is reported beside it.

- `code/projected_search.py` holds every step, and `run_projected.bat 8` runs them (about two hours on a laptop). It reads `results_leakfix/lfo_refit` and writes only to `results_projected`.
- Cost of a projected kernel: three circuits per point and bandwidth (one per measurement basis), each with one embedding. PLS designs also pay for refitting in every inner fold.
- For circuits with one block, the projected kernel has a closed classical formula. The script uses it, and `python projected_search.py selftest` checks it against state simulation.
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
python ../code/paper_numbers.py results_projected
python ../code/make_figures_projected.py ../figures_projected results_projected
```

## Contents

```
code/       all Python scripts and the Windows .bat files that ran them (run from code/; the scripts import each other)
results/    the result files used in the paper (CSV and text reports; each run also wrote a *_design.txt before computing)
requirements.txt
```

## Setup

Python 3.13 was used. Other recent versions should work.

```
pip install -r requirements.txt
cd code
python qkcommon.py --selftest
```

OpenML, MedMNIST and UCR datasets are downloaded on first use and cached in `code/data_cache/`.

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
| **v2.3.0** Joint search with projected kernels, its shots, device noise and positive controls; main result of the paper | `run_projected.bat` | `results_projected/*` |

`run_onestudy.bat 8` first runs every step in a quick mode on two datasets, stops if any step fails, and then runs the full study (about 7 hours on an 8-core laptop). Finished steps are skipped when it is started again. `results_onestudy/SUMMARY.txt` lists the status of every step.

Figures: `make_figures_final.py` (loading-cost figure, Fig. 4) and `make_figures_projected.py` (Pareto front and noise figure, Figs 5 and 6; `make_part2_figures_refit.py` draws the v2.2.0 version and `make_part2_figures_lfo.py` the v2.1.0 version). The version 2.0.0 figure scripts `make_figures_onestudy.py` and `make_part2_figures_onestudy.py` are kept.

New options of `pareto_search.py`: `QK_METHODS` (reductions searched), `QK_RECOMPUTE` (recompute only these reductions), `QK_ADD_NOCZ` (add circuits without CZ gates), `QK_DROP_NOCZ` (leave them out when re-selecting), `QK_REFIT_COST` (count the PLS refitting circuits when re-selecting), `QK_COST` (`all` or `2q`, the cost used for ranking) and `--reselect` (select again from saved result files without new computing).

## Use of AI assistance

Parts of the code were written with the assistance of Claude (Anthropic). The author reviewed all code and results.

## How to cite

If you use this code, its methods or its result files, please cite the paper above and the archived code (Zenodo; every version has its own DOI, shown on the Zenodo page of that version; version 2.2.0 is 10.5281/zenodo.25597840; `CITATION.cff` gives the details). The paper reference will be updated here when it is published.

## Licence

MIT, see `LICENSE`.
