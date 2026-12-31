# Result files

Every number and figure of the paper is read from these folders. The folder names are fixed, because the scripts read them. Most folders hold a `SUMMARY.txt`, `report.txt` or `*_report.txt` to read first, tables with one row per split (`*cells.csv`), and a `*_design.txt` or plan written before the run.

## Used in the paper

| Folder | Content | Made by (in `code/`) | Paper |
|---|---|---|---|
| `results_faircost` | **Main result**: corrected costs, selected designs, price of entanglement (`price_of_entanglement.txt`) | `entanglement_price/fair_costs.py`, `entanglement_price.py` | 4.1, 4.3, 4.4; Figs. 4 to 6; S2 |
| `results_newdata` | The 12 new datasets | `entanglement_price/new_datasets.py` | 4.4; Figs. 4 and 6 |
| `results_projected` | Joint search with projected kernels, 14 datasets, and its controls | `design_search/projected_search.py` | 4.1, 4.3; Figs. 4 and 5 |
| `results_corrected_selection` | Shots, device noise and positive controls with corrected selections; teacher's features without test points | `entanglement_price/corrected_selection*.py` | 4.5, 4.7; Fig. 7; S5, S6 |
| `results_equal_shots` | Both circuits at the same number of shots | `finite_shots/equal_shots.py`, `gain_by_dataset.py` | 4.1; Fig. 3; S5 |
| `results_cz_mechanism` | Gates or estimator | `finite_shots/cz_mechanism.py` | S10 |
| `results_noise_structure` | Consistent and independent errors | `finite_shots/noise_structure.py` | S10 |
| `results_v17_checks` | Matrix repair, class weights, exact kernels | `finite_shots/v17_checks*.py` | S11 |
| `results_later_checks` | Further noise draws, per-point estimate | `later_checks/` | S9 |
| `results_beta_confirm` | One bandwidth, confirmation on 15 datasets | `fixed_bandwidth/beta_confirm.py` | 4.6; Fig. 8; S8 |
| `results_beta_tuning` | One bandwidth, first test (failed) | `fixed_bandwidth/beta_tuning.py` | 4.6; S8 |
| `results_noise_fullsize` | Fixed design under noise at full training size | `entanglement_price/noise_fullsize.py` | 4.5; S5 |
| `results_review` | Tests with datasets as units, RBF kernels on the 15 datasets | `entanglement_price/review_checks.py`, `later_checks/rbf15.py` | 3.9, 4.6; Fig. 8 |
| `results_onestudy` | Common encodings, design choices, layouts under noise; `figres/` holds the data of Figs. S1 and S2 | `run/run_onestudy.py` | 4.2; Figs. S1 to S3; S3 to S5 |
| `results_shots_20` | Common encodings at finite shots, 20 datasets | `run/run_shots_20.bat` | 4.2; S3 |
| `results_leakfix` | Search and controls with reductions refitted in every inner fold; input of the joint search | `run/run_leakfix.py`, `run_lfo.py` | 4.3, 4.7; S4, S6 |
| `results_costfirst` | First selection of version 2.4.0. Its costs are replaced by `results_faircost`; its shot runs are read by the corrected ones | `design_search/cost_first_search.py` | input |

## Earlier versions, kept for comparison or as input

| Folder | Content | Made by |
|---|---|---|
| `results_part1_bacc` | Common encodings, 16 datasets | `run/run_part1_bacc.bat` |
| `results_modalities_main` | Common encodings on images and time series | `run/run_modalities.bat` |
| `results_modalities_pareto` | Search on images and time series; input of `results_leakfix` | `run/run_modalities.bat` |
| `results_pareto` | Search of version 2.0.0, with the label leak; input of `results_leakfix` | `run/run_pareto.bat` |
| `results_pareto_shots` | Its designs at finite shots | `run/run_pareto_shots.bat` |
| `results_pareto_device` | Its designs under device noise | `run/run_pareto_device.bat` |
| `results_pareto_device_bc` | The same, bias corrected | `run/run_pareto_device_bc.bat` |
| `results_pareto_control` | Positive controls of version 2.0.0 | `run/run_pareto_control.bat` |
| `results_pareto_control_teacher` | The same with teacher labels | `run/run_teacher_control.bat` |
| `results_noisy_control_teacher` | The same under noise | `run/run_teacher_control.bat` |
| `results_expressibility` | Expressibility of the searched circuits | `run/run_expressibility.bat` |
| `results_v2` | First revision; gate counts | `run/run_v2.bat` |
