# PhotonDistill2 (round-3 candidate R3-DISTILL+): corrected-optics log

Regenerated after the 2026-12 haemoglobin-conversion correction (no factor of four). Code: `python/oxydrop_ml/photon/distill2.py`; evaluation: `results/photon/distill2_eval/TABLE.csv`; paired comparison: `distill2_compare.csv`. Stress levels are simulations, not measurements.

## Verdict

At L0 the corrected 3-seed ensemble scores 0.784 TM balanced accuracy, below chain_v1 (paired -0.012 [-0.091, +0.012]) and statistically indistinguishable from PhotonDistill (+0.017 [-0.007, +0.048]). It remains better than chain_v1 at L3-L5 and X1.

| level | TM bal. acc. [95 % CI] | paired diff vs chain_v1 [95 % CI] | people better | coverage / answered acc. |
|---|---|---|---|---|
| L0 | 0.784 [0.596, 0.834] | -0.012 [-0.091, +0.012] | 4/6 | 0.69 / 0.933 |
| L1 | 0.711 [0.574, 0.790] | -0.093 [-0.197, +0.008] | 2/6 | 0.61 / 0.963 |
| L2 | 0.712 [0.557, 0.791] | -0.031 [-0.132, +0.100] | 2/6 | 0.67 / 0.923 |
| L3 | 0.698 [0.555, 0.789] | +0.133 [+0.001, +0.248] | 4/6 | 0.58 / 0.918 |
| L4 | 0.695 [0.558, 0.785] | +0.097 [+0.011, +0.195] | 6/6 | 0.53 / 0.926 |
| L5 | 0.704 [0.562, 0.779] | +0.170 [+0.027, +0.249] | 5/6 | 0.35 / 0.910 |
| X1 | 0.682 [0.547, 0.748] | +0.174 [+0.044, +0.284] | 6/6 | 0.40 / 0.861 |

Null controls at L0: null 0.543, d1_null 0.525, d2_null 0.444. Per-fold nested choices: `distill2_fold_info.json`. Exported weights: `distill2_weights.json`; app export: `models/distill.json`. The exported refit uses all six Hoffman people; the numbers above evaluate the LOSO training procedure, not that exported artifact.
