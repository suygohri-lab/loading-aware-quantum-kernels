# Plan: load the training data once, tune only the kernel width

Written 2026-12-28, before any width-tuning result was computed. The published numbers of the fixed design
(v12, Table 6, and results_projected/search in the public repository, v2.3.0) were known when this was written.

## Question
The fixed design (projected kernel, one block, no CZ gates, PCA features, largest n in {4, 8, 12} with 2n <= d) is tuned
over 12 bandwidths s, and each s needs the training data loaded again. If the data are loaded once at one fixed s, and
only the kernel width beta and the SVM constant C are tuned in software, is the accuracy kept, and is the
loading cost still lower once the shots needed are counted?

## Arms (same datasets, 20 outer splits, inner 3-fold folds, balanced accuracy, tie rule and C grid as v12)
- TUNE-S (reference, the published design): 12 values of s, beta = beta0(s) = 1/(3n Var F), 4 values of C.
- ONCE (primary): s fixed at 0.25; beta = m * beta0(0.25), m = 2^-5 ... 2^6 (12 values), 4 values of C.
- ONCE at s = 0.1 and s = 0.5: sensitivity only; the primary arm is not changed after seeing them.
- FIXED (control): s = 0.25, beta0, only C tuned. Shows whether tuning beta matters at all.

Why s = 0.25: the bandwidth selected most often in the paper is 0.5 (median); the small-s limit of Prop. 4 is still within
about 10% at 0.25 and fails at 0.5; the shots needed grow about as 1/s^2, so a smaller s wastes them.
Why 12 values of m: the same number of tried settings as TUNE-S, so neither arm gets more tuning freedom.

## Datasets
The 14 search datasets and the 12 new datasets are analysed separately. s = 0.25 was motivated by results on the 14, so
the 12 new datasets are the confirmatory set.

## Step 0, reproduction
TUNE-S must reproduce the published fixed design: per split on the 14 (saved cells), per dataset on the 12 (Table 6,
to 0.1 points). Any dataset that does not reproduce is reported and named.

## Step 1, without shot noise
Primary endpoint: ONCE(0.25) minus TUNE-S, balanced accuracy averaged over datasets in each split, 95% corrected
resampled-t interval (ratio 1/9), as in the paper.
Accuracy is KEPT if the lower limit is above -2 points, on the 14 and on the 12, each by itself.

## Step 2, finite shots
Every Pauli expectation value is a binomial sample with S = 100, 300, 1000, 2000, 5000, 10000, 20000, 50000, 100000 shots.
Both arms tune AND predict from the sampled values (beta0 from the sampled values too). One noise draw per split.
Shots needed S*: the smallest S from which the loss to noise-free TUNE-S stays non-inferior (lower limit > -2 points)
at every larger S. The same reference is used for both arms.
Loading cost = circuits x shots: TUNE-S 3 (12 N + N_te) S*, ONCE 3 (N + N_te) S*. Gates per circuit are the same.
The saving SURVIVES if cost(TUNE-S) / cost(ONCE) is above 1, on the 14 and on the 12.
Secondary: the paper's own convention (s, beta and C chosen without noise, only the final kernel sampled).

## What would count as a negative result
Step 1 fails on either set, or the cost ratio in Step 2 is 1 or less on either set. Either will be reported as such.
