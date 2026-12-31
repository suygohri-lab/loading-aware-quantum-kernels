# Plan: confirm loading once at s = 0.5 on unused datasets

Written 2026-12-28, after the first test (PLAN_beta_tuning.md) and before any result on the datasets below.
In the first test the planned value s = 0.25 failed, because the shots cancelled the saving on the 12 new datasets.
s = 0.5 was only a sensitivity arm there. It kept the accuracy and saved loading cost on both sets.
This run tests that observation with s = 0.5 fixed in advance, on datasets used nowhere in the paper or the first test.

## Arms
- TUNE-S (reference): the fixed design of v12, 12 values of s, published beta, 4 values of C.
- ONCE: s = 0.5; beta = m x published beta, m = 2^-5 ... 2^6 (12 values), 4 values of C.
- FIXED (control): s = 0.5, published beta, only C tuned.
No other value of s is run. Splits, folds, metric, tie rule, cap at 500 points and preprocessing are those of v12.

## Datasets
Candidates: steel-plates-fault, waveform-5000, satimage, mfeat-fourier, texture, wall-robot-navigation,
first-order-theorem-proving, eeg-eye-state, MagicTelescope, heart-statlog, parkinsons, har, GesturePhaseSegmentationProcessed
(OpenML), MoteStrain and Strawberry (UCR).
Conditions, as for the 12 new datasets of v12: numeric, no missing values, at least 8 features, at least 20 points per class after
the cap. A candidate that cannot be downloaded, has another name than expected or breaks a condition is left out and named,
before any accuracy is computed. At least 10 must remain, otherwise nothing starts. All that remain are reported.
Of steel-plates-fault the last six columns are dropped: they mark the other fault types and so give away the class.
A column named id is dropped.
hill-valley was considered and left out: a kernel on PCA features is expected to be near chance there, which would make any
two arms look equal.

## Shots
S = 100, 300, 1000, 2000, 5000, 10000, 20000, 50000, 100000. Tuning and prediction both use the sampled values.
Three independent noise draws per split, averaged, because one draw made the shot counts of the first test unsteady.
Shots needed S*: the smallest S from which the loss to noise-free TUNE-S has a lower 95% limit above -2 points at every
larger S. Loading cost = circuits x shots: TUNE-S 3 (12 N + N_te) S*, ONCE 3 (N + N_te) S*.

## Decision
Mean over datasets in each split, 95% corrected resampled-t interval (ratio 1/9).
CONFIRMED if both hold:
  A. without shot noise, ONCE minus TUNE-S has a lower limit above -2 points;
  B. cost(TUNE-S) / cost(ONCE), each at its own S*, is above 1.
Otherwise NOT CONFIRMED, and reported as such.
Robustness, reported whatever the outcome: ONCE at 10 S shots minus TUNE-S at S shots for S = 1000 and 2000 (nearly equal
loading cost); intervals with datasets as units; ONCE minus FIXED (does tuning beta matter).
