# Extra analyses for v15, planned 2026-12-29 before running them

All of these were added after the results of the paper were known, in answer to a pre-submission review of v14.2.
They are reported as such, whatever they show.

1. Change of the CZ gain under shot noise. Same 72 design comparisons, 26 datasets, 20 splits, equal shots, C retuned.
   Two further noise draws (new seeds) are averaged with the first. Reported: (gain at S shots) minus (exact gain),
   paired by split and design, for S = 1000, 10,000, 100,000. Units: datasets.
2. CZ gain without datasets near the ceiling or the floor. Ceiling: mean balanced accuracy of the best exact entangling
   design above 95%. Floor: below 60%, or for more than two classes below 1.2 times chance. Also with the three digit pairs merged.
3. Per-point estimate of the entangling fidelity kernel from M random local measurement settings, 20 splits, C retuned
   on the noisy training kernel. M = 8, 32, 64; 1000 and 10,000 shots per setting. Compared with pair circuits at the
   same shots per circuit, all datasets and by qubit number.
4. RBF on the 15 confirmation datasets: the same 2n principal components, the same common range, the same 12 widths,
   the same C values and folds as the load-once kernel; and RBF on all standardised features. Main comparison: load-once
   kernel (exact) minus RBF on the same components, over datasets.
5. From saved results: load-once kernel against the best entangling design on the 26 datasets; closed classical forms
   against RBF; share of splits behind the 20-fold factor; bootstrap interval of the 4.4-fold saving (datasets resampled);
   the saving against the number of bandwidth values; a check of the 87-fold ratio by PCA and PLS.
