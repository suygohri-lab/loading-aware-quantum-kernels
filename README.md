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

`run_onestudy.bat 8` first runs every step in a quick mode on two datasets, stops if any step fails, and then runs the full study (about 7 hours on an 8-core laptop). Finished steps are skipped when it is started again. `results_onestudy/SUMMARY.txt` lists the status of every step.

Figures: `make_figures_final.py` (loading-cost figure, Fig. 4) and `make_part2_figures_lfo.py` (Pareto front and noise figure, Figs 5 and 6). The version 2.0.0 figure scripts `make_figures_onestudy.py` and `make_part2_figures_onestudy.py` are kept.

New options of `pareto_search.py`: `QK_METHODS` (reductions searched), `QK_RECOMPUTE` (recompute only these reductions), `QK_ADD_NOCZ` (add circuits without CZ gates), `QK_DROP_NOCZ` (leave them out when re-selecting), `QK_COST` (`all` or `2q`, the cost used for ranking) and `--reselect` (select again from saved result files without new computing).

## Use of AI assistance

Parts of the code were written with the assistance of Claude (Anthropic). The author reviewed all code and results.

## Licence

MIT, see `LICENSE`.
