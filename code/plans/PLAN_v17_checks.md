# Plan: checks after the second simulated review (30 December 2026, written before the run)
Exploratory. All earlier results were known. Simulation, 26 datasets, 20 splits, 216 pairs of designs, saved designs and bandwidths. Whatever comes out is reported.

A. Repair of the sampled fidelity matrix. The paper sets negative eigenvalues to zero. Alternatives: no repair; shift (add the size of the most negative eigenvalue to the diagonal); clip and rescale to unit diagonal, with the prediction rows rescaled alike; clip and project the prediction rows on the kept eigenvectors. 1000 and 10 000 shots, one noise draw (draw 0 of the earlier test), C tuned on the repaired matrix. Questions: does the CZ gain with each kernel's own estimator, the gain with pairs for both, or the estimator effect (point by point minus pairs, no CZ) change sign or significance?

B. Class weights. SVM with weights inversely proportional to class size, C tuned again, with and without weights, same designs and bandwidths. Questions: exact CZ gain; fixed design minus best entangling fidelity design; fixed design minus searched RBF; on all 26 datasets and on those with a majority share of 0.8 or more. The designs are not searched again with weights.

C. Description of the exact kernels (no explanation is claimed). (1) Accuracy of both circuits at both selected bandwidths, to separate the gates from the bandwidth that is selected with them. (2) Centred alignment of each kernel with the labels (known: 0.292 and 0.287) and with the nearest RBF kernel on the same features (largest over the 12 widths). (3) Rank correlation over datasets of the gain with the difference in label alignment, in effective dimension, and in alignment with the RBF kernel; bootstrap 95% intervals.

Units: datasets, 95% t intervals; comparisons with the fixed design also as in the paper over splits where needed. No correction for multiple tests.

## Addition, 30 December 2026, written after A to C were known
A showed that the paper's repair costs the pairwise kernels accuracy, and that projecting the prediction rows as well (clip_both), no repair, or a shift removes much of this cost. Two results depend on it, so both are repeated with no repair and with clip_both beside the paper's repair:
D. The second test of Section S10 (consistent against independent errors), one draw, 1000 and 10 000 shots, C tuned.
E. The shots needed by the fidelity designs of the 14 search datasets (best fidelity design of any circuit; best entangling fidelity design), at the saved C as before.
Whatever comes out is reported. The repair of the paper stays the main analysis.
