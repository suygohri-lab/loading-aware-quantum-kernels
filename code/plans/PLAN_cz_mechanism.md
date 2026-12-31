# Why does the CZ gain disappear at finite shots? (written before any result, 30 Dec 2026)
EXPLORATORY: planned after the main results and the equal-shots results were known.

Question: with exact kernels the CZ chain adds 0.9 points; at 1000 to 100 000 shots no gain is detected. Which property explains this?

Data: the 26 datasets, the same 20 splits, the 216 saved pairs of designs (with and without CZ), each at its own saved bandwidth s.
C is tuned again by 3-fold CV on each sampled kernel, as in Table S11. Shots per circuit: 1000, 10 000, 100 000. Three noise draws, with the same random numbers as Table S11.

Kernels compared
- cz_pair: with CZ, one circuit per pair of points (as in the paper)
- no_point: without CZ, three Pauli circuits per point (as in the paper)
- no_pair: without CZ, but one circuit per pair. NEW control. In the paper the two circuits also use different estimators, so a larger loss with CZ could come from the estimator and not from the gates.
- with CZ at the bandwidth of the circuit without CZ: exact measures only (separates the gates from the bandwidth)

Measures (training kernels)
1. mean and SD of the off-diagonal kernel values; eigenvalues of the centred kernel
2. centred effective dimension and centred kernel-target alignment, exact and sampled
3. error of the sampled centred kernel, relative to the exact centred kernel (Frobenius norm), and its slope against shots
4. hidden label share: the part of the centred labels that lies on eigenvectors of the exact centred kernel whose eigenvalue is below the largest eigenvalue (in size) of the centred sampling error

Hypothesis (a guess that may fail) and its predictions. Difference = with CZ minus without; 95% t interval over 26 datasets
- P1 the CZ kernel values are smaller and closer together: mean and SD differences below zero
- P2 more label information sits in small eigenvalues: effective dimension and hidden label share (1000 shots) differences above zero
- P3 the relative kernel error is larger with CZ at equal shots; both errors fall as shots^(-1/2) (slope -0.5 within 0.05)
- P4 (main test) over the 26 datasets, the difference in hidden label share at 1000 shots goes with the difference in accuracy loss at 1000 shots: Spearman correlation above zero, bootstrap 95% interval excludes zero
- P5 the loss comes from the circuit, not from the estimator. The extra loss splits exactly into
  circuit part = loss(cz_pair) - loss(no_pair) and estimator part = loss(no_pair) - loss(no_point). The circuit part excludes zero.

Reading: supported only if P1 to P5 all hold. If P5 fails because the estimator part carries the loss, the explanation is the way the kernel is measured. Every other correlation is descriptive. All results are reported, also negative ones.
A correlation over 26 datasets does not prove a cause.
