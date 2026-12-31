# Checks of Section S9

Run from `results/`. New output goes to `results_later_checks_rerun/` (or the folder in the variable `OUT`), so the saved files stay as they are.

| Command | What it does |
|---|---|
| `python ../code/later_checks/tables.py` | all numbers and tables of Section S9, from saved results (seconds) |
| `python ../code/later_checks/grid_and_bootstrap.py` | saving against the length of the grid, bootstrap of the shots needed (from saved results) |
| `python ../code/later_checks/robustness_cz_mechanism.py`, `robustness_noise_structure.py` | robustness of the two tests of Section S10 (from saved results) |
| `python ../code/later_checks/per_point_estimate.py 0 1 20` | per-point estimate of the entangling kernel; new kernels, hours. Arguments: worker, number of workers, splits |
| `python ../code/later_checks/rbf15.py 0 1` | RBF kernels on the 15 datasets of the bandwidth test; new kernels |
| `DRAW=1 python finite_shots/equal_shots.py A 0 1` (from `code/`) | further noise draws of the paired comparison |

`spot_check.py` holds helper functions of `per_point_estimate.py`. Saved output: `results/results_later_checks/` (`per_point_*.csv`, 520 splits; `equal_shots_draw1_A_*.csv` and `equal_shots_draw2_A_*.csv`; `v15_numbers.json`, the values printed in the paper; `PLAN.md`, written before the runs) and `results/results_review/rbf15_cells.csv`.
