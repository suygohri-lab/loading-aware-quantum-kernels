# Equal-shots check of the paired comparison (written before the run, 29 Dec 2026)
Question: does the CZ chain still add accuracy when both circuits are measured with the same finite number of shots?
- Data: the 26 datasets, the same 20 splits, the saved designs (216 pairs of designs and datasets).
- With CZ: one compute-uncompute circuit per pair of points. Without CZ: three Pauli-basis circuits per point. Equal shots: 1000, 10,000, 100,000.
- Main analysis (A): all pairs, one noise draw per split; bandwidth s from the exact kernels, C retuned by 3-fold CV on the noisy training kernel. Averaged over designs and splits, 95% t interval over datasets, as in Section 4.1.
- Second analysis (B): the best entangling fidelity design of each split (one design per split) and its twin; s AND C retuned on noisy kernels.
- Check: exact-kernel scores must equal the saved scores.
- Known before the run: an earlier check (best design, 10 splits, two draws, only C retuned) gave -0.5, -0.3 and 0.5 points.
