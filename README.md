# Loading-Aware Design of Quantum Kernels

Code and result files for the paper

> Suyash and Shilpa. *Loading-Aware Design of Quantum Kernels: The Price of Entanglement on Classical Benchmark Data.* (2026).

A quantum kernel loads its data again for every circuit, every shot and every bandwidth tried. This study counts the gates of that loading and measures what they add to the accuracy. The main comparison runs the same circuits with and without their chain of CZ gates on 26 public datasets. All results come from classical **simulation**. No quantum hardware or IBM account is needed.

## Where to find things

| Folder | Content | Start with |
|---|---|---|
| `code/` | all scripts, sorted by topic | [`code/README.md`](code/README.md), one line for every script |
| `results/` | the saved result files; every number of the paper is read from them | [`results/README.md`](results/README.md), folder by folder, with the section of the paper |
| `docs/` | figures, history and release notes | [`docs/FIGURES.md`](docs/FIGURES.md), the script and the data file of every figure |

```
code/
  shared/               circuits, datasets, splits, tuning
  entanglement_price/   main result: costs with and without CZ gates, fixed design, new datasets
  design_search/        joint search over circuits, features and kernels
  finite_shots/         gain of the CZ gates at finite shots
  fixed_bandwidth/      one bandwidth fixed in advance
  positive_controls/    problems made by a quantum kernel
  common_encodings/     angle, IQP, ZZ and amplitude encodings
  design_choices/       layouts, re-uploading, feature reduction
  later_checks/         checks of Section S9
  figures/              all figures (earlier versions in figures/earlier/)
  hardware/             scripts for a real device, not used in the paper
  plans/                plans written before the runs
  run/                  launchers of the long runs (first versions in run/earlier/)
  folders.py            lets the scripts find each other; keep it here
```

## Setup

Python 3.13 was used. Other recent versions should work.

```
pip install -r requirements.txt
cd code
python shared/qkcommon.py --selftest
```

## Reproduce the main results from the saved files (minutes)

```
cd results
python ../code/entanglement_price/fair_costs.py compile        # compiled gates of every circuit
python ../code/entanglement_price/fair_costs.py select         # costs and selected designs, 14 datasets
python ../code/entanglement_price/fair_costs.py new            # the same for the 12 new datasets
python ../code/entanglement_price/entanglement_price.py        # gates and accuracy with and without CZ gates
python ../code/later_checks/tables.py                          # tables of Section S9
python ../code/figures/make_figures_v21.py ../figures          # all figures
```

These commands write to `results/results_faircost/`, `results/results_later_checks_rerun/` and `figures/`.

## Run the experiments again (hours)

Shot noise is simulated with fixed seeds. Single cells can still differ slightly between computers and library versions.

The launchers in `code/run/` start the full runs, for example `run_cz_mechanism.bat 8` for 8 processes. They write to `code/results_*` and expect the results of earlier steps there; copy those from `results/` first. On Linux or macOS, set the variables of the `.bat` file and run its `python` lines from `code/`. Datasets from OpenML, MedMNIST and the UCR archive are downloaded on first use and cached in `code/data_cache/`.

All experiments select models by balanced accuracy on one shared grid, set by

```
QK_METRIC=bacc   QK_TIE=middle   QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8
```

## Versions

Version 2.4.0 belongs to the paper. It moved the scripts into folders; up to version 2.3.0 they were all directly in `code/`. [`docs/HISTORY.md`](docs/HISTORY.md) explains how the study grew, and `docs/RELEASE_NOTES_*.md` lists the changes.

## Use of AI assistance

Claude (Anthropic) assisted with writing the code and ran part of the analyses. The paper describes its use in the Methods section and the Acknowledgments.

## How to cite

Please cite the paper above and the archived code. Every version has its own DOI on Zenodo; version 2.3.0 is [10.5281/zenodo.25634168](https://doi.org/10.5281/zenodo.25634168). `CITATION.cff` gives the details.

## Licence

MIT, see [`LICENSE`](LICENSE).
