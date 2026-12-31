# Where every figure comes from

All figures are vector files drawn by matplotlib with one script:

```
cd results
python ../code/figures/make_figures_v21.py ../figures
```

Every plotted value is read from the files below when the script runs. Means, intervals and ratios are computed from them; none is typed in. The shaded band of ±2 points is the equivalence margin of the paper. In Figs. 3 and S3 the points are moved slightly sideways so that they do not hide each other.

| Figure | Shows | Data (in `results/`) | Made by (in `code/`) |
|---|---|---|---|
| 1 | What the kernels load | diagram. The data points and the decision regions are computed when it is drawn, from the breast cancer data of scikit-learn (70 points, two principal components); an illustration, not a result |  |
| 2 | Circuits | the circuits that were simulated (`code/design_search/pareto_device.py`), drawn by `QuantumCircuit.draw("mpl")` of Qiskit |  |
| 3 | Gain of the CZ chain at finite shots | `results_equal_shots/gain_by_dataset.csv` | `finite_shots/gain_by_dataset.py` |
| 4 | Gain of the CZ chain by dataset | `results_projected/joint_nocz/ps_cells.csv`, `results_newdata/cells.csv`, `results_faircost/compiled_gates.csv` | `design_search/projected_search.py`, `entanglement_price/new_datasets.py`, `entanglement_price/fair_costs.py` |
| 5 | Accuracy against gates | `results_projected/joint_nocz/ps_cells.csv`, `results_faircost/selected.csv`, `results_faircost/compiled_gates.csv` | `design_search/projected_search.py`, `entanglement_price/fair_costs.py` |
| 6 | Fixed design by dataset | `results_faircost/selected.csv`, `results_faircost/selected_new.csv` | `entanglement_price/fair_costs.py` |
| 7 | Accuracy against shots | `results_corrected_selection/shots_cells.csv` | `entanglement_price/corrected_selection.py` |
| 8 | One fixed bandwidth | `results_beta_confirm/cells.csv`, `results_review/rbf15_cells.csv` | `fixed_bandwidth/beta_confirm.py`, `later_checks/rbf15.py` |
| S1 | Common encodings | `results_onestudy/figres/qs_paired_vs_rbf.csv`, `gate_counts.csv` and `loading_counts.csv` in the same folder | `common_encodings/qubit_scaling_study.py`, `gate_counts.py`, `loading_counts.py` |
| S2 | Reduction before amplitude encoding | `results_onestudy/figres/v2_reduction_pooled.csv` | `common_encodings/reduction_study_bacc.py`, `v2_analysis.py` |
| S3 | Entangling layouts under noise | `results_onestudy/gdevice/gd_cells.csv` | `design_choices/graph_device.py` |

`make_figures_v21.py` builds on `make_figures_v19.py`, `v15`, `v12` and `make_paper_figures.py` in the same folder; all five are needed.
