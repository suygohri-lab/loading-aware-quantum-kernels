# v2.3.0: Projected kernels in the joint search

**New main result.** The joint search now chooses between exact fidelity kernels, their Nyström approximation and projected kernels (`code/projected_search.py`, `run_projected.bat`, results in `results/results_projected/`). The minimum-cost design within the accuracy margin matches the best exact fidelity design with 73 times fewer two-qubit gates (95% interval 54 to 99, geometric mean over 14 datasets). The search restricted to fidelity kernels, released in v2.2.0, saves 4.5 times.

**How to read it.** Most selected designs are projected kernels of one-block circuits, which have a closed classical formula. The saving is one of quantum cost and not a quantum advantage. The selected designs were about one point of balanced accuracy below an RBF kernel searched with the same effort; equivalence within two points was not shown.

**Also new.** Finite shots, device noise and positive controls for the new designs; an RBF reference on the noisy test subsets; an RBF kernel on the teacher's features in the positive controls; the saving for margins between 0 and 0.03; `paper_numbers.py`, which prints the numbers of the paper from the saved files; `make_figures_projected.py` for Figs 5 and 6.

**Correction.** The saving of successive halving given with v2.2.0 (52% of the search circuits) left out the cost of refitting PLS in the first stage. With that cost included it is 47% for the fidelity-only search, and 39% for the full search.

**Unchanged.** All results of v2.2.0 and earlier are kept, and all earlier commands still work. Local folder names were removed from the new log files.
