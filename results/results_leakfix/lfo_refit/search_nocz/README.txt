Re-selection with the circuits without CZ gates included and the PLS refit cost counted (no new computing).
Command: QK_S_GRID=0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8 QK_REFIT_COST=1 python pareto_search.py --reselect results_pareto results_modalities_pareto results_leakfix/search_part --out results_leakfix/lfo_refit/search_nocz
Gives the no-CZ comparison of the paper: q_best - q_default 3.89 [2.59, 5.19] points; 61% of q_knee designs use no CZ gates.
