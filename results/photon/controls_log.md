# Control models: is the robustness of the physics inversion just the baseline-relative DC colour?

Code: `python/oxydrop_ml/photon/controls.py` (`cd python && python -m oxydrop_ml.photon.controls`; tables: `... controls --table`). Tests: `python/oxydrop_ml/tests/test_photon_controls.py`.
Score files: `results/photon/scores/ctl_{dc_lr,dc_ror_lr,dc_hr_lr}__L0..L5.csv`, `__X1.csv`, and the null controls `ctl_*_null__L0.csv`. Evaluator: `python -m oxydrop_ml.photon.evalkit` (rows in `TABLE.csv`, `TABLE.md`, `STRESS.csv`).

## Models

All three are class-balanced logistic regressions on the calibration-relative features of the shipped chain (`oxydrop.chain.deltas`: window feature minus the median over the windows ending within the first 60 s of the same recording), computed from the degraded raw RGB. No physics model, no neural network.

| model | inputs |
|---|---|
| `ctl_dc_lr` | dc_R, dc_G, dc_B: mean over the 10 s window of ln(rgb + 1) per channel, minus the first-minute median (3 features) |
| `ctl_dc_ror_lr` | the 3 DC values + ratio-of-ratios ror_RG, ror_RB, ror_GB (ln ratio of the AC standard deviations) + perfusion index pi_R, pi_G, pi_B (ln AC standard deviation per channel) (9 features) |
| `ctl_dc_hr_lr` | the 3 DC values + dHR (heart-rate change vs the first minute, the chain's peak-based estimator) (4 features) |

Protocol (same harness as `chain_v1` in `baselines_stress.py`, whose loaders, degraded-feature hook and score writer are reused): leave-one-person-out over the 5,644 evaluated windows, both hands together. Per fold the standardiser and the logistic regression are fit on the clean training people only. C in {0.001, 0.01, 0.1, 1, 10} is chosen by the inner person-grouped 5-fold CV of the training people (criterion: `metrics.time_matched` TM bal. acc., fixed threshold 0.5). The `answer` flag is `|p - 0.5| >= c` with c from `common.choose_band` (smallest c whose answered inner-OOF windows reach accuracy and bal. acc. >= 0.90). The model is not refit per level; only the held-out person's two recordings are degraded (`stress.degrade`, `stress.degrade_x`, baseline minute included), and the features are recomputed from them. The held-out labels are read only to score. The tests check that scrambling the held-out person's labels, times and features changes no C, threshold, abstain half-width or training score.

Chosen C per fold (6 folds): `ctl_dc_lr` 0.001 in all folds; `ctl_dc_ror_lr` 0.01, 0.1, 0.001 x4; `ctl_dc_hr_lr` 0.01, 0.001 x4, 0.1. Abstain half-width c: 0.14 to 0.21 (`dc_lr`), 0.21 to 0.39 (`dc_ror_lr`), 0.15 to 0.25 (`dc_hr_lr`). Coverage of `answer` is 45 to 57 % (`dc_lr`), 34 to 50 % (`dc_ror_lr`), 54 to 72 % (`dc_hr_lr`); TM below uses the forced decision `pred` at full coverage, as for every model.

Null controls (the held-out person's recordings replaced by a constant colour, same pipeline): TM bal. acc. 0.500 for all three (`null_check` ok).

**2026-12 optics correction.** This log's tables were regenerated after the haemoglobin extinction conversion fix. The control score files themselves are optics-independent refits and were also regenerated; `twin_inverse` and `twin_inverse_noresid` were refit and rescored under the corrected simulator.

## TM bal. acc. [95 % person-bootstrap CI] by level

Source: `TABLE.csv` (2000 person resamples, simulated stress, 6 held-out people, so the CIs are wide).

| model | L0 | L1 | L2 | L3 | L4 | L5 | X1 |
|---|---|---|---|---|---|---|---|
| chain_v1 | 0.796 [0.64, 0.86] | 0.811 [0.63, 0.86] | 0.699 [0.58, 0.80] | 0.513 [0.47, 0.55] | 0.559 [0.50, 0.59] | 0.527 [0.48, 0.58] | 0.489 [0.43, 0.54] |
| twin_inverse_noresid | 0.684 [0.56, 0.77] | 0.679 [0.56, 0.77] | 0.666 [0.56, 0.76] | 0.681 [0.61, 0.74] | 0.654 [0.58, 0.71] | 0.616 [0.55, 0.67] | 0.627 [0.57, 0.67] |
| twin_inverse | 0.720 [0.57, 0.81] | 0.717 [0.58, 0.78] | 0.699 [0.58, 0.81] | 0.580 [0.53, 0.63] | 0.559 [0.52, 0.62] | 0.539 [0.49, 0.62] | 0.551 [0.52, 0.61] |
| ctl_dc_lr | 0.744 [0.54, 0.85] | 0.738 [0.54, 0.84] | 0.701 [0.53, 0.78] | 0.673 [0.51, 0.75] | 0.641 [0.53, 0.73] | 0.569 [0.53, 0.61] | 0.630 [0.50, 0.72] |
| ctl_dc_ror_lr | 0.701 [0.54, 0.78] | 0.679 [0.54, 0.77] | 0.663 [0.53, 0.75] | 0.611 [0.55, 0.66] | 0.571 [0.52, 0.64] | 0.553 [0.50, 0.64] | 0.590 [0.53, 0.64] |
| ctl_dc_hr_lr | 0.694 [0.55, 0.79] | 0.695 [0.56, 0.79] | 0.666 [0.57, 0.77] | 0.531 [0.46, 0.59] | 0.597 [0.56, 0.63] | 0.588 [0.52, 0.67] | 0.540 [0.50, 0.57] |

Paired person-bootstrap difference in TM bal. acc. to `twin_inverse_noresid` at the same level (model minus reference; [95 % CI]; * = CI excludes 0):

| model | L0 | L1 | L2 | L3 | L4 | L5 | X1 |
|---|---|---|---|---|---|---|---|
| chain_v1 | +0.113 [+0.00, +0.21]* | +0.132 [+0.01, +0.21]* | +0.033 [-0.05, +0.09] | -0.168 [-0.24, -0.09]* | -0.095 [-0.17, -0.02]* | -0.089 [-0.14, -0.03]* | -0.138 [-0.22, -0.06]* |
| twin_inverse | +0.037 [-0.03, +0.09] | +0.038 [-0.01, +0.07] | +0.033 [-0.03, +0.09] | -0.100 [-0.17, -0.03]* | -0.095 [-0.18, -0.01]* | -0.078 [-0.14, -0.00]* | -0.076 [-0.12, -0.03]* |
| ctl_dc_lr | +0.060 [-0.03, +0.14] | +0.058 [-0.03, +0.14] | +0.035 [-0.05, +0.13] | -0.008 [-0.11, +0.08] | -0.013 [-0.12, +0.06] | -0.048 [-0.12, +0.01] | +0.003 [-0.09, +0.08] |
| ctl_dc_ror_lr | +0.017 [-0.04, +0.07] | +0.000 [-0.06, +0.06] | -0.003 [-0.07, +0.06] | -0.069 [-0.13, -0.00]* | -0.083 [-0.16, +0.02] | -0.064 [-0.14, +0.02] | -0.037 [-0.08, -0.00]* |
| ctl_dc_hr_lr | +0.011 [-0.06, +0.06] | +0.015 [-0.05, +0.07] | +0.001 [-0.08, +0.08] | -0.149 [-0.21, -0.07]* | -0.057 [-0.11, +0.02] | -0.029 [-0.10, +0.04] | -0.087 [-0.13, -0.04]* |

Interpretation: after the optics correction the physics-only inversion is still more robust than chain v1 at levels 3-5 and X1, but the simple calibration-relative DC control is close to it at several levels. The control question therefore remains open rather than supporting a strong claim that the robustness is uniquely physical; the residual-headed inversion is not robust in the same way once its clean-input support gate is applied.


## Caveats

* Simulation, 6 held-out people: the CIs are wide and differences of about 0.05 are not resolved. The controls are not claimed better than the physics path; the point is that the current data cannot separate the physics inversion from the calibration-relative DC cue.
* The DC features are relative to the first minute of the same degraded recording, so a multiplicative attenuation constant over the recording cancels by construction. Different camera gain or colour processing could break that cancellation.
* TM uses the forced decision `pred` at full coverage. The physics path's own `answer` coverage falls to zero at L4-L5 after the input-support gate.
* These tables intentionally omit superseded experimental variants that were not regenerated after the optics correction.
