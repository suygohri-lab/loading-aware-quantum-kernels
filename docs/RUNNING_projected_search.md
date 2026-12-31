# Projected kernels in the joint search

**To run:** copy `projected_search.py`, `run_projected.py` and `run_projected.bat` into the `code` folder, next to
`pareto_search.py`. Open a terminal there and type `run_projected.bat 8`. Wait for "PREFLIGHT PASSED". If it stops,
run the same command again; finished steps are skipped. Send back `results_projected\SUMMARY.txt`.

It reads `results_leakfix\lfo_refit` and writes only to `results_projected`. No published file is changed.

| Step | What it answers |
|---|---|
| search, joint | Is the cheapest design within the margin now a projected kernel, how accurate is it, how much does it save? |
| joint_nocz | The same with circuits that have no CZ gates |
| shots | How many shots does each selected design need, and what does it cost with them? |
| device | Projected designs and an RBF reference on the noisy test subsets |
| control_* | Does the search recover the planted advantage now? Does RBF on the teacher's own features match the teacher? |
| noisy_* | The control designs under device noise |

**Choices to check**

1. Cost is 3 circuits per point and bandwidth, with one embedding each. PLS designs also pay for refitting in each fold.
   Measurement rotations are not counted as loading gates.
2. The best exact fidelity design stays the baseline, so the new saving compares directly with the published 4.5.
3. The shots step samples each expectation value separately, as in Part 1 of the paper.
4. Designs with 12 qubits are left out of the noise simulation and counted in the report.
5. Successive halving is not repeated for the larger search, so the published 52% applies only to the old one.

**Worth knowing before the result:** for circuits with one block, G(4,1), G(8,1) and G(12,1), the projected kernel has a
simple closed formula. The script uses it, and the self-test checks it against the full simulation. An ordinary computer
can therefore calculate these kernels directly, and the paper should say so if they are selected.

The design is written down in the header of `projected_search.py` before any result exists.
