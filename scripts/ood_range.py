"""Training range of the window amplitude for the generic low-AC guard (0.1th percentile of Hoffman windows).

    python scripts/ood_range.py     # writes results/ml/ood_ac_range.csv
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(os.environ.get('OXY_CACHE', os.path.expanduser('~/.cache/oxydrop')), 'data')
cut = -6.02  # 0.1th percentile of Hoffman training window max log-AC/DC (FINAL_MODEL.json)
rows = []
for ds in ('hoffman', 'mths', 'butppg'):
    m = pd.read_parquet(f'{D}/{ds}/meta.parquet', columns=['abs_lac_R', 'abs_lac_G', 'abs_lac_B'])
    x = np.nanmax(m.values, axis=1); x = x[np.isfinite(x)]
    if ds == 'hoffman':
        assert abs(float(np.quantile(x, 0.001)) - cut) < 0.01, 'cut no longer matches the Hoffman 0.1th percentile'
    for q in (0.1, 1, 5, 50):
        v = float(np.quantile(x, q / 100)); rows.append(dict(dataset=ds, n_windows=len(x), percentile=q, lac_max=round(v, 3), ac_ratio_percent=round(100 * float(np.exp(v)), 4), cut=cut, share_below_cut=round(float((x < cut).mean()), 4)))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, 'results/ml/ood_ac_range.csv'), index=False)
print(out.to_string(index=False))
