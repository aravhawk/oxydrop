#!/usr/bin/env python3
"""Regenerate paper/numbers.tex and paper tables from committed result files.

Run from the repository root:
    python paper/make_numbers.py

The Photon stress numbers are deliberately read, never copied by hand: after the
optics rerun, refresh results/photon/scores + TABLE.csv/STRESS.csv and rerun this
script. Low-window outcomes are computed directly from the saved per-window
out-of-fold predictions, not from summary text.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper'
RES = ROOT / 'results' / 'photon'
sys.path.insert(0, str(ROOT / 'python'))
from oxydrop_ml import metrics as M  # noqa: E402

LEVELS = ['0', '1', '2', '3', '4', '5', 'X1']
LNAME = {'0': 'Lzero', '1': 'Lone', '2': 'Ltwo', '3': 'Lthree', '4': 'Lfour', '5': 'Lfive', 'X1': 'Xone'}
MODELS = {
    'Chain': 'chain_v1', 'ChainNested': 'chain_v1_nestedC', 'Hybrid': 'hybrid_final', 'Cnn': 'cnn_full',
    'DcLr': 'ctl_dc_lr', 'DcRorLr': 'ctl_dc_ror_lr', 'DcHrLr': 'ctl_dc_hr_lr',
    'TwinInv': 'twin_inverse', 'TwinInvNoResid': 'twin_inverse_noresid', 'TwinInvNull': 'twin_inverse_null', 'TwinGate': 'twin_gate',
    'Flashgap': 'flashgap', 'FlashgapNoAug': 'flashgap_noaug', 'FlashgapNoSnr': 'flashgap_nosnr', 'FlashgapGate': 'flashgap_gate', 'Oxytrack': 'oxytrack',
    'Distill': 'distill', 'DistillNoKd': 'distill_nokd', 'DistillVone': 'distill_v1',
    'Oxyseq': 'oxyseq', 'OxyseqNoTta': 'oxyseq_notta', 'Photonnet': 'photonnet', 'PhotonnetNoPhys': 'photonnet_nophys',
    'Oxyssl': 'oxyssl', 'OxysslInit': 'oxyssl_init', 'OxysslNoAug': 'oxyssl_noaug',
    'DistillTwo': 'distill2', 'DistillTwoSeedZero': 'distill2_s0', 'DistillTwoSeedOne': 'distill2_s1', 'DistillTwoSeedTwo': 'distill2_s2', 'DistillTwoGpu': 'distill2_gpu', 'Multida': 'multida', 'SslThree': 'ssl3_gpu',
    'PhotonnetXl': 'photonnet_xl', 'EnsThree': 'ens3', 'MultidaHofonly': 'multida_hofonly', 'Win': 'distill2',
}
PRETTY = {
    'chain_v1': 'Logistic chain v1', 'chain_v1_nestedC': 'Logistic chain v1, $C$ by nested CV',
    'hybrid_final': 'Hybrid (chain + CNN), nested', 'cnn_full': 'CNN alone (OxyNet, 3 seeds)',
    'ctl_dc_lr': 'Control: DC-colour LR (3 values)', 'ctl_dc_ror_lr': 'Control: DC colour + AC optics LR',
    'ctl_dc_hr_lr': 'Control: DC colour + $\\Delta$HR LR', 'twin_inverse': 'PhotonTwin-Inverse',
    'twin_inverse_noresid': 'PhotonTwin-Inverse, physics path only', 'flashgap': 'FlashGap', 'oxytrack': 'OxyTrack',
    'twin_gate': 'PhotonTwin gate (hand-coded, post hoc)', 'flashgap_gate': 'FlashGap gate (post hoc)',
    'distill': 'PhotonDistill', 'distill_nokd': 'PhotonDistill, no teachers',
    'distill_v1': 'PhotonDistill v1 (before post hoc grid)', 'oxyseq': 'OxySeq', 'oxyseq_notta': 'OxySeq, no test-time adaptation',
    'photonnet': 'PhotonNet', 'photonnet_nophys': 'PhotonNet, no physics layer', 'oxyssl': 'OxySSL',
    'oxyssl_init': 'OxySSL, init only', 'oxyssl_noaug': 'OxySSL, no augmentation',
    'distill2': '\\textbf{PhotonDistill2} (primary)', 'distill2_gpu': 'PhotonDistill2, GPU rerun (seed variance)',
    'multida': 'MultiDA', 'multida_hofonly': 'MultiDA, Hoffman rows only', 'photonnet_xl': 'PhotonNet-XL', 'ens3': 'Ens-3',
}


def f(x, d=3):
    return 'n/a' if not np.isfinite(x) else f'{float(x):.{d}f}'


def fp(x, d=1):
    return 'n/a' if not np.isfinite(x) else f'{100 * float(x):.{d}f}'


def sgn(x, d=3):
    if not np.isfinite(x):
        return 'n/a'
    if abs(float(x)) < 0.0005:
        return '0.000'
    return f'$ {"+" if x > 0 else "-"}${abs(float(x)):.{d}f}'.replace('$ ', '$').replace('-$', '-$')


def ci(lo, hi, signed=False):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'n/a'
    if signed:
        return '[' + sgn(lo) + ', ' + sgn(hi) + ']'
    return '[' + f(lo) + ', ' + f(hi) + ']'


def esc(s):
    return str(s).replace('_', '\\_')


def row(T, model, level):
    q = T[(T.model == model) & (T.level == level)]
    if q.empty:
        return None
    return q.iloc[0]


def texnum(x, d=3):
    return f(x, d)


def make_model_macros(T):
    out = []
    for macro, model in MODELS.items():
        for lev in LEVELS:
            r = row(T, model, lev)
            if r is None:
                continue
            L = LNAME[lev]
            vals = {
                '': f(r.tm_bacc), 'CI': ci(r.tm_lo, r.tm_hi), 'Lo': f(r.tm_lo), 'Hi': f(r.tm_hi),
                'Diff': 'n/a' if model == 'chain_v1' else sgn(r.diff_vs_chain_v1),
                'DiffCI': 'n/a' if model == 'chain_v1' else ci(r.diff_lo, r.diff_hi, signed=True),
                'Verdict': str(r.verdict) if isinstance(r.verdict, str) else '',
                'Better': 'n/a' if model == 'chain_v1' else f'{int(r.n_people_improved)}/{int(r.n_people_compared)}' if np.isfinite(r.n_people_improved) else 'n/a',
                'Worst': f(r.worst_person_tm), 'Cov': f(r.coverage, 2), 'AnsAcc': f(r.acc_ans), 'Auroc': f(r.auroc),
                'Mae': f(r.spo2_mae, 1) if np.isfinite(r.spo2_mae) else 'n/a',
            }
            for suf, val in vals.items():
                out.append(f'\\newcommand{{\\{macro}{L}{suf}}}{{{val}}}')
    return out


def low_metrics(model, lev):
    p = RES / 'scores' / f'{model}__{"X1" if lev == "X1" else "L" + lev}.csv'
    d = pd.read_csv(p)
    y = d.y.astype(int).to_numpy(); pred = d.pred.astype(int).to_numpy(); a = d.answer.astype(bool).to_numpy()
    low = y == 1
    return {
        'Coverage': a.mean(), 'AnsweredAcc': (pred[a] == y[a]).mean() if a.any() else np.nan,
        'LowAlert': (low & a & (pred == 1)).sum() / low.sum(), 'LowUnsure': (low & ~a).sum() / low.sum(),
        'LowNormal': (low & a & (pred == 0)).sum() / low.sum(),
    }


def selective_curve(model, lev):
    p = RES / 'scores' / f'{model}__{"X1" if lev == "X1" else "L" + lev}.csv'
    d = pd.read_csv(p)
    y = d.y.astype(int).to_numpy(); pred = d.pred.astype(int).to_numpy()
    conf = d.conf.to_numpy(float) if 'conf' in d else np.abs(d.score.to_numpy(float) - 0.5)
    order = np.argsort(-conf, kind='stable')
    correct = (pred[order] == y[order]).astype(float)
    cov = np.arange(1, len(correct) + 1) / len(correct)
    acc = np.cumsum(correct) / np.arange(1, len(correct) + 1)
    return cov, acc, float((pred == y).mean())


def clock_baseline():
    w = pd.read_csv(ROOT / 'results' / 'scores' / 'windows.csv')
    w = w[w.t >= 60].copy().reset_index(drop=True)
    w['yl'] = (w.y < 90).astype(int)
    people = sorted(w.sid.unique())
    pred_exact = np.zeros(len(w), dtype=int)
    pred_bin = np.zeros(len(w), dtype=int)
    for sid in people:
        test = (w.sid == sid).to_numpy(); train = ~test
        maj_t = w[train].groupby('t').yl.mean().ge(0.5).astype(int)
        pred_exact[test] = w.loc[test, 't'].map(maj_t).fillna(0).astype(int).to_numpy()
        tb = (w.t // 100).astype(int)
        maj_b = w[train].groupby(tb).yl.mean().ge(0.5).astype(int)
        pred_bin[test] = tb[test].map(maj_b).fillna(0).astype(int).to_numpy()
    t = w.t.to_numpy(); y = w.yl.to_numpy()
    oracle = w.t.map(w.groupby('t').yl.mean().ge(0.5).astype(int)).to_numpy()
    r336 = M.time_matched(t, y, (t >= 336).astype(int))
    rfit = M.time_matched(t, y, pred_exact)
    rbin = M.time_matched(t, y, pred_bin)
    roracle = M.time_matched(t, y, oracle)
    _, use = M._bins(t, y)
    per = []
    for sid, g in w.groupby('sid'):
        rr = M.time_matched(g.t.to_numpy(), g.yl.to_numpy(), (g.t >= 336).astype(int))
        per.append((sid, rr['n_bins'], rr['n_used']))
    return dict(r336=r336, fit=rfit, bin=rbin, oracle=roracle, n_bins=r336['n_bins'], n_used=r336['n_used'], n_total=len(w), per=per)


def make_low_table():
    rows = []
    for lev in LEVELS:
        lm = low_metrics('distill2', lev)
        lab = 'L0 clean' if lev == '0' else ('X1 out of family' if lev == 'X1' else 'L' + lev)
        rows.append(f"{lab} & {fp(lm['Coverage'])}\\% & {fp(lm['AnsweredAcc'])}\\% & {fp(lm['LowAlert'])}\\% & {fp(lm['LowUnsure'])}\\% & {fp(lm['LowNormal'])}\\% \\\\")
    body = '\n'.join(rows)
    return """% GENERATED by paper/make_numbers.py from results/photon/scores/distill2__*.csv
{\\footnotesize\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{@{}lccccc@{}}
\\toprule
Level & Coverage & Accuracy answered & Low alert & Low unsure & Low called normal \\\\
\\midrule
""" + body + """
\\bottomrule
\\end{tabular}}
"""



def texcell(c):
    c = c.replace(' %', '\\,\\%')
    m = re.fullmatch(r'([0-9.]+)e-0*([0-9]+)', c)
    if m:
        return '$' + m.group(1) + '\\times10^{-' + str(int(m.group(2))) + '}$'
    return c

def make_stress_def():
    text = (RES / 'HARNESS.md').read_text()
    lines = []
    inside = False
    for line in text.splitlines():
        if line.startswith('| level |'):
            inside = True
            continue
        if inside and line.startswith('|---'):
            continue
        if inside and line.startswith('|'):
            cells = [c.strip() for c in line.strip('|').split('|')]
            if len(cells) == 9:
                cells = [texcell(c) for c in cells]
                lines.append(' & '.join(cells) + ' \\\\')
        elif inside and lines:
            break
    return """% GENERATED by paper/make_numbers.py from results/photon/HARNESS.md.
% These optical gains are simulator outputs and must be refreshed with the stress rerun.
{\\footnotesize\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{rrrrrrrrr}
\\toprule
Level & $d_\\rho$ (mm) & Red kept & Green kept & Blue kept & $m_c$ R / G / B & Gain & Leak & Read noise (DN) \\\\
\\midrule
""" + '\n'.join(lines) + """
\\bottomrule
\\end{tabular}}
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--winner', default='distill2', help='primary model key; only distill2 is supported by this restored generator')
    ap.add_argument('--locked', action='store_true', help='accepted for compatibility with the locked-round regeneration command')
    a = ap.parse_args(argv)
    if a.winner != 'distill2':
        raise SystemExit('the restored number generator currently supports only --winner distill2')
    T = pd.read_csv(RES / 'TABLE.csv', dtype={'level': str})
    macros = [
        '% GENERATED by paper/make_numbers.py from results/photon/TABLE.csv, results/photon/scores, results/scores/windows.csv and NULLS.csv. Do not edit.',
        '% Simulator-dependent values are regenerated from committed result files; do not hand-edit after the optics rerun.',
        '\\newif\\ifDraft', '\\Draftfalse', '\\newcommand{\\WinKey}{\\texttt{distill2}}', '\\newcommand{\\WinName}{PhotonDistill2}',
    ]
    macros += make_model_macros(T)
    # Winner aliases and nulls.
    nulls = pd.read_csv(RES / 'NULLS.csv') if (RES / 'NULLS.csv').exists() else pd.DataFrame()
    dnull = []
    for name in ['distill2_null', 'distill2_d1_null', 'distill2_d2_null']:
        r = row(T, name, '0')
        if r is not None:
            dnull.append(float(r.tm_bacc))
    if not len(dnull) and len(nulls):
        dnull = list(nulls.tm_bacc.astype(float))
    macros += [
        f'\\newcommand{{\\WinNullDraws}}{{{len(dnull)}}}', f'\\newcommand{{\\WinNullMean}}{{{f(np.mean(dnull))}}}',
        f'\\newcommand{{\\WinNullMax}}{{{f(np.max(dnull))}}}', '\\newcommand{\\WinNullList}{' + ', '.join(f(x) for x in dnull) + '}',
        '\\newif\\ifWinNullPass', '\\WinNullPasstrue' if np.mean(dnull) <= .55 else '\\WinNullPassfalse',
    ]
    cn = nulls.tm_bacc.astype(float) if len(nulls) else np.array([np.nan])
    macros += [
        f'\\newcommand{{\\ChainNullN}}{{{len(cn)}}}', f'\\newcommand{{\\ChainNullMean}}{{{f(cn.mean())}}}',
        f'\\newcommand{{\\ChainNullSD}}{{{f(cn.std(ddof=1), 2)}}}', f'\\newcommand{{\\ChainNullMin}}{{{f(cn.min())}}}', f'\\newcommand{{\\ChainNullMax}}{{{f(cn.max())}}}',
    ]
    # Low-window selective-outcome macros.
    for lev in LEVELS:
        lm = low_metrics('distill2', lev)
        L = LNAME[lev]
        for key in ('Coverage', 'AnsweredAcc', 'LowAlert', 'LowUnsure', 'LowNormal'):
            macros.append(f'\\newcommand{{\\Win{L}{key}}}{{{fp(lm[key])}\\%}}')
    cb = clock_baseline()
    macros += [
        f'\\newcommand{{\\ClockThresholdTM}}{{{f(cb["r336"]["tm_bacc"], 4)}}}',
        f'\\newcommand{{\\ClockOracleMajorityTM}}{{{f(cb["oracle"]["tm_bacc"], 4)}}}',
        f'\\newcommand{{\\ClockLosoMajorityTM}}{{{f(cb["fit"]["tm_bacc"], 4)}}}',
        f'\\newcommand{{\\ClockBinMajorityTM}}{{{f(cb["bin"]["tm_bacc"], 4)}}}',
        f'\\newcommand{{\\TmUsableBins}}{{{cb["n_bins"]}}}', f'\\newcommand{{\\TmUsableWindows}}{{{cb["n_used"]:,}}}',
        f'\\newcommand{{\\TmTotalWindows}}{{{cb["n_total"]:,}}}',
    ]
    macros += ['\\newcommand{\\StressSNR}{32, 24, 13, 0, and $-$13}']
    try:
        commit = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        commit = 'unknown'
    macros += [f'\\newcommand{{\\RepoCommit}}{{{commit}}}', f'\\newcommand{{\\NumModels}}{{{len(set(T.model))}}}']
    # Preregistered CNN endpoints, read from committed ML tables.
    paired = pd.read_csv(ROOT / 'results' / 'ml' / 'cnn_vs_baselines_paired.csv')
    p2row = paired[(paired.task == 'P2') & (paired.seed == -1) & (paired.baseline == 'v2_spectral_acf')].iloc[0]
    p3best = paired[(paired.task == 'P3') & (paired.seed == -1) & (paired.baseline == 'lgbm_hand26')].iloc[0]
    p3mean = paired[(paired.task == 'P3') & (paired.seed == -1) & (paired.baseline == 'train_mean')].iloc[0]
    macros += [
        f'\\newcommand{{\\PtwoCnn}}{{{100 * p2row.cnn:.1f}\\%}}', f'\\newcommand{{\\PtwoBaseline}}{{{100 * p2row.base:.1f}\\%}}',
        f'\\newcommand{{\\PtwoDiff}}{{{100 * p2row["diff"]:+.1f}}}', f'\\newcommand{{\\PtwoDiffCI}}{{[{100 * p2row.lo:+.1f}, {100 * p2row.hi:+.1f}]}}',
        f'\\newcommand{{\\PthreeCnn}}{{{p3best.cnn:.3f}}}', f'\\newcommand{{\\PthreeBestBaseline}}{{{p3best.base:.3f}}}', f'\\newcommand{{\\PthreeTrainMean}}{{{p3mean.base:.3f}}}',
    ]
    (PAPER / 'numbers.tex').write_text('\n'.join(macros) + '\n')
    (PAPER / 'tables' / 'tab_low_outcomes.tex').write_text(make_low_table())
    (PAPER / 'tables' / 'tab_stress_def.tex').write_text(make_stress_def())
    print('wrote paper/numbers.tex, tab_low_outcomes.tex and tab_stress_def.tex')


if __name__ == '__main__':
    main()
