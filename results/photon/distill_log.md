# PhotonDistill (round-2 candidate R2B): corrected-optics log

Regenerated after the 2026-12 haemoglobin-conversion correction (no factor of four). Code: `python/oxydrop_ml/photon/distill_student.py`; evaluation: `results/photon/distill_eval/TABLE.csv`. Stress levels are simulations, not measurements.

## Verdict

At L0 the corrected 3-seed ensemble scores 0.739 TM balanced accuracy, below chain_v1 (paired -0.057 [-0.129, -0.015]). It remains better than chain_v1 under high simulated stress (see L3-L5/X1).

| level | TM bal. acc. [95 % CI] | paired diff vs chain_v1 [95 % CI] | people better | coverage / answered acc. |
|---|---|---|---|---|
| L0 | 0.739 [0.569, 0.820] | -0.057 [-0.129, -0.015] | 1/6 | 0.65 / 0.914 |
| L1 | 0.710 [0.564, 0.792] | -0.101 [-0.196, -0.003] | 1/5 | 0.61 / 0.934 |
| L2 | 0.691 [0.588, 0.772] | -0.008 [-0.120, +0.126] | 2/6 | 0.60 / 0.936 |
| L3 | 0.687 [0.560, 0.775] | +0.174 [+0.039, +0.284] | 6/6 | 0.48 / 0.916 |
| L4 | 0.689 [0.548, 0.781] | +0.130 [+0.016, +0.221] | 6/6 | 0.43 / 0.930 |
| L5 | 0.709 [0.566, 0.784] | +0.182 [+0.030, +0.254] | 6/6 | 0.27 / 0.928 |
| X1 | 0.690 [0.549, 0.782] | +0.202 [+0.019, +0.333] | 5/6 | 0.30 / 0.872 |

Null controls at L0: d1_null 0.578, null 0.474, d2_null 0.463. Seed, ablation and fold details are in the score files, `distill_fold_info.json`, and `distill_eval/TABLE.csv`. The exported refit uses all six Hoffman people; the numbers above evaluate the LOSO training procedure, not that exported artifact.
