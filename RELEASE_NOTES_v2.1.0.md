# v2.1.0: Correct label leakage in model selection; add circuits without CZ gates

**Correction.** In v2.0.0, PLS and mutual-information feature selection were fitted on the whole outer training part before the inner cross-validation, so validation labels influenced model selection. Both are now refitted inside every inner fold, except in the entangling-layout study, which still selects its features by mutual information before the inner folds (see README). Outer test scores were not affected, but the selected designs and all results built on them changed. The paper reports the corrected results.

**Added.** Circuits without CZ gates as a separate comparison in the design search; options to control the search and the selection (`QK_METHODS`, `QK_RECOMPUTE`, `QK_ADD_NOCZ`, `QK_DROP_NOCZ`, `QK_COST`, `--reselect`); corrected results in `results/results_leakfix/` (design search, finite shots, device noise, positive controls, reduction and PLS studies); runners `run_leakfix.bat` and `run_lfo.bat`; figure scripts for the corrected figures.

**Unchanged.** The v2.0.0 results are kept for comparison. Every v2.0.0 command still works.
