"""Regenerate the OpenOximetry clock-alignment input.

The original `openox_align.csv` was produced by an earlier one-off heart-rate
cross-correlation analysis that was not committed. This module is the documented,
deterministic replacement generator. It uses only credentialed local input files
and writes a small CSV; no row-level data leave the machine.

Output schema: `encounter_id,aligned,Lstar,corr,n_overlap`. `Lstar` is integer
seconds in the convention consumed by `openox.py`: the reference series trails
the PPG, so a window ending at PPG time t is labelled by the reference mean over
[t - 10 + Lstar, t + Lstar).

Run from the repository root after installing the package:

    python -m oxydrop_ml.data.openox_align --out ~/.cache/oxydrop/raw/openox_align.csv

Input roots default to `OXY_OPENOX` / `OXY_DATA` exactly as in `openox.py`.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from oxydrop.hr import estimate_hr  # noqa: E402
from oxydrop_ml.data import OXY_DATA  # noqa: E402
from oxydrop_ml.data.openox import load_ref, per_second, read_ppg, ref_cols, ref_median, to_30hz  # noqa: E402

FS = 30
WIN = 10
SOS = butter(3, [0.7, 4.0], btype='band', fs=FS, output='sos')


def ppg_hr(red: np.ndarray, ir: np.ndarray, fs: float) -> np.ndarray:
    """1 Hz trailing-window heart-rate series (bpm) from contact red/IR PPG.

    Index s is the estimate for the ten seconds ending at second s. Entries before
    the first complete window, or where neither channel locks, are NaN.
    """
    r, _ = to_30hz(red, fs)
    i, _ = to_30hz(ir, fs)
    if r is None or i is None:
        return np.array([])
    n = min(len(r), len(i))
    r, i = r[:n], i[:n]
    filt = [sosfiltfilt(SOS, x) for x in (r, i)]
    primary = int(np.argmax([x.std() for x in filt]))
    out = np.full(n // FS + 1, np.nan)
    for sec in range(WIN, len(out)):
        a, b = (sec - WIN) * FS, sec * FS
        cand = [estimate_hr(filt[c][a:b], FS) for c in ((primary, 1 - primary) if n else (primary,))]
        good = [e for e in cand if e['valid']]
        if good:
            out[sec] = good[0]['hr']
    return out


def trailing_mean(x: np.ndarray, win: int = WIN, min_valid: int = 5) -> np.ndarray:
    """Trailing `win`-second means at integer endpoints, indexable like `ppg_hr`.

    Entry s is the mean over source samples [s - win, s), matching the interval
    convention used for labelled windows in `openox.py`.
    """
    x = np.asarray(x, float)
    out = np.full(len(x) + 1, np.nan)
    ok = np.isfinite(x)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    cc = np.concatenate([[0], np.cumsum(ok)])
    for sec in range(win, len(out)):
        a, b = sec - win, sec
        n = cc[b] - cc[a]
        if n >= min_valid:
            out[sec] = (cs[b] - cs[a]) / n
    return out


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 30 or x[ok].std() < 1e-9 or y[ok].std() < 1e-9:
        return np.nan, int(ok.sum())
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), int(ok.sum())


def choose_lag(ppg: np.ndarray, ref: np.ndarray, grid=range(-30, 31)) -> dict:
    """Choose L maximizing raw-HR plus five-second-change correlation.

    Positive L means `ref[t + L]` matches `ppg[t]`, the same convention as
    `openox.py`. Both raw HR and HR changes are used so a constant heart-rate
    segment cannot dominate the clock estimate.
    """
    rows = []
    for lag in grid:
        if lag >= 0:
            x, y = ppg[:len(ppg) - lag], ref[lag:lag + len(ppg) - lag]
        else:
            x, y = ppg[-lag:], ref[:len(ref) + lag]
        m = min(len(x), len(y))
        x, y = x[:m], y[:m]
        c0, n0 = _corr(x, y)
        c5, _ = _corr(x[5:] - x[:-5], y[5:] - y[:-5])
        score = np.nansum([c0, c5])
        rows.append(dict(lag=int(lag), corr=c0, corr_delta=c5, score=score, n_overlap=min(n0, m)))
    if not rows or not np.isfinite([r['score'] for r in rows]).any():
        return dict(lag=np.nan, corr=np.nan, score=np.nan, margin=np.nan, n_overlap=0, profile=rows)
    scores = np.array([r['score'] for r in rows], float)
    best_i = int(np.nanargmax(scores))
    order = np.argsort(np.where(np.isfinite(scores), scores, -np.inf))
    second = scores[order[-2]] if len(order) > 1 else np.nan
    best = rows[best_i]
    return dict(lag=best['lag'], corr=best['corr'], score=best['score'], margin=best['score'] - second, n_overlap=best['n_overlap'], profile=rows)


def generate(raw=None, out=None, min_corr=0.20, min_overlap=180, min_margin=0.02, limit=None):
    """Write the alignment CSV and return its frame."""
    raw = raw or os.environ.get('OXY_OPENOX', f'{OXY_DATA}/openox')
    active = os.environ.get('OXY_OPENOX_ALIGN', f'{OXY_DATA}/openox_align.csv')
    if limit is not None:
        if limit <= 0:
            raise ValueError('--limit must be positive')
        if not out or os.path.realpath(out) == os.path.realpath(active):
            raise ValueError('--limit is diagnostic only: pass an explicit --out path distinct from the active alignment CSV')
    out = out or active
    rows = []
    paths = sorted(glob.glob(f'{raw}/waveforms/*/*_ppg.hea'))
    if not paths:
        raise FileNotFoundError(f'no OpenOximetry PPG headers under {raw}/waveforms')
    paths = paths[:limit]
    for k, hea in enumerate(paths):
        e = os.path.basename(hea)[:-8]
        base = hea[:-4]
        csvs = glob.glob(f'{raw}/waveforms/*/{e}_2hz.csv')
        row = dict(encounter_id=e, aligned=False, Lstar=np.nan, corr=np.nan, n_overlap=0)
        try:
            if not csvs:
                raise ValueError('no 2 Hz CSV')
            pp = read_ppg(base)
            if pp is None:
                raise ValueError('missing red/IR channel')
            d = load_ref(csvs[0])
            t0r = float(d.t.iloc[0])
            kk = min((-1, 0, 1), key=lambda z: abs(pp['tod'] + 86400 * z - t0r))
            pstart = pp['tod'] + 86400 * kk
            hr_ppg = ppg_hr(pp['red'], pp['ir'], pp['fs'])
            hr_ref = per_second(ref_median(d, ref_cols(d)['hr'], 30, 220), d.t.values - pstart, len(hr_ppg))
            hr_ref_win = trailing_mean(hr_ref)
            m = min(len(hr_ref_win), len(hr_ppg))
            z = choose_lag(hr_ppg[:m], hr_ref_win[:m])
            ok = bool(np.isfinite(z['corr']) and z['corr'] >= min_corr and z['n_overlap'] >= min_overlap and z['margin'] >= min_margin)
            row.update(aligned=ok, Lstar=float(z['lag']) if ok else np.nan, corr=z['corr'], n_overlap=int(z['n_overlap']))
        except Exception as exc:
            row['error'] = str(exc)[:120]
        rows.append(row)
        if k % 25 == 0:
            print(f'openox_align {k}/{len(paths)}', flush=True)
    ans = pd.DataFrame(rows)
    if not ans['corr'].notna().any():
        raise RuntimeError('no encounter produced a usable alignment correlation; not overwriting the alignment CSV')
    parent = os.path.dirname(os.path.abspath(out))
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as staging:
        tmp = os.path.join(staging, 'alignment.csv')
        ans.to_csv(tmp, index=False)
        os.replace(tmp, out)
    print(f'wrote {out}: {int(ans.aligned.sum())}/{len(ans)} aligned')
    return ans


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', help='OpenOximetry root (default OXY_OPENOX)')
    ap.add_argument('--out', help='output CSV (default OXY_OPENOX_ALIGN)')
    ap.add_argument('--limit', type=int, help='process a positive number of encounters for diagnostics (requires a separate --out)')
    ap.add_argument('--min-corr', type=float, default=0.20)
    ap.add_argument('--min-overlap', type=int, default=180)
    ap.add_argument('--min-margin', type=float, default=0.02)
    a = ap.parse_args(argv)
    generate(a.raw, a.out, a.min_corr, a.min_overlap, a.min_margin, a.limit)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
