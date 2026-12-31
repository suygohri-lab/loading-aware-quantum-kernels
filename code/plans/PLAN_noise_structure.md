# Why does point-by-point noise cost less accuracy than pair-by-pair noise? (30 Dec 2026)
EXPLORATORY: planned after the CZ-mechanism results (RESULTS.md, 30 Dec) were known. Written before the full run.

REVISED ONCE after a small test (4 datasets, 1 split). In the first version, "equal size" meant equal variance of each entry. The test showed that this is not the size that matters: much of the point-by-point error is common to a whole row or column of the matrix and vanishes when the matrix is centred (relative centred error 0.19, against 0.92 for independent errors of the same entry variance). An SVM ignores an error common to a whole prediction row, because its coefficients sum to zero. The arms `scaled` and `sized` below therefore match the CENTRED error, the measure used in the CZ run. The test had also printed accuracies of the first version for these 4 datasets (most differences pointed the predicted way), so the predictions are not blind to them.

Known: for the circuit without CZ at 1000 shots, measuring point by point loses 1.5 points and pair by pair 3.5, although the centred relative matrix error is larger point by point (0.27 against 0.22).

Hypothesis (may fail): what matters is whether the errors are consistent, not only how large they are.
Point by point, each training point has one noisy description, used in the training matrix and again for prediction. Pair by pair, every entry has its own error.

Data and tuning: as in the CZ-mechanism run (26 datasets, 20 splits, 216 designs, circuit without CZ only, saved bandwidth, C tuned again by 3-fold CV, shots 1000, 10 000, 100 000, three noise draws). Simulation only.

Six ways to add noise to the same exact kernel

| Arm | Size of the errors | Consistency of the errors |
|---|---|---|
| point | point by point | consistent (as in the paper) |
| fresh | point by point | training matrix as in `point`; the training points are measured AGAIN for the prediction rows (also inside the CV) |
| indep | same variance of each entry as `point` | every entry independent |
| scaled | same centred error as `point`, in the training matrix and in the prediction rows | every entry independent |
| pair | pair by pair | every entry independent (as in the CZ run) |
| sized | same centred training error as `pair`: point by point with the shots changed | consistent |

`point` and `scaled` differ only in the structure of the error, at the point-by-point size. `sized` and `pair` do so at the pair-by-pair size (prediction-row errors are then matched only roughly and are reported). `fresh` breaks only the link between training and prediction. Independent errors in `indep` and `scaled` are normal.
Centred error of a prediction row: minus its mean, minus the column means of the training error, plus the training grand mean.

Predictions: accuracy lost at 1000 shots, mean over designs and splits, 95% t interval over 26 datasets
- Q1 (main, both parts must hold) consistent errors cost less at equal centred size: scaled - point above zero, AND pair - sized above zero
- Q2 breaking only the link between training and prediction costs accuracy: fresh - point above zero
- Q3 the errors common to rows and columns would cost accuracy if they were independent: indep - scaled above zero
- Q4 with consistent errors, the training matrix is closer to a valid kernel: the share of negative eigenvalues (absolute sum of the negative ones over the absolute sum of all, before repair) is lower for point than for scaled, and lower for sized than for pair

Reading
- Q1 holds: consistency explains the lower loss, beyond the size of the error. Q2 shows whether the link between training and prediction is part of it.
- Q1 fails: consistency does not explain it, and the paper says that the reason is open.
- 10 000 and 100 000 shots, 4/8/12 qubits, and scores at the saved C (no retuning) are secondary and descriptive.
All results are reported, also negative ones. The test says nothing about hardware noise.
