# v2.2.0: Count the loading cost of refitting PLS inside the inner folds

**Correction to the cost.** Since v2.1.0, PLS is refitted inside every inner cross-validation fold, so a PLS design must evaluate its kernel entries anew in each fold. v2.2.0 counts these circuits (about three times as many for PLS designs; `QK_REFIT_COST=1`) and selects the designs again from the saved results, with no new search. Finite shots, device noise and the noisy positive controls were replayed for the re-selected designs (`run_lfo_refit.bat`, results in `results/results_leakfix/lfo_refit/`). The comparison that also allows circuits without CZ gates was selected again in the same way (`results/results_leakfix/lfo_refit/search_nocz/`, command in its README). The paper reports these results.

**Unchanged.** The v2.1.0 and v2.0.0 results are kept for comparison, and all earlier commands still work.
