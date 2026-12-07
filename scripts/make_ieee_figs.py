#!/usr/bin/env python3
"""Regenerate the paper's three photon-result PDF figures from current CSV artifacts."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results', 'photon')
OUT = os.path.join(ROOT, 'paper', 'figures_ieee')
META = {'CreationDate': None}
BLUE, GREY = '#2E6F9E', '#9AA9BC'
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False})


def table():
    return pd.read_csv(os.path.join(RES, 'TABLE.csv'), dtype={'level': str})


def row(t, model, level):
    return t[(t.model == model) & (t.level == level)].iloc[0]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', metadata=META)
    plt.close(fig)
    print('wrote', os.path.join('paper', 'figures_ieee', name))


def fig_bar(t):
    c, w = row(t, 'chain_v1', '0'), row(t, 'distill2', '0')
    vals = np.array([c.tm_bacc, w.tm_bacc]); lo = np.array([c.tm_lo, w.tm_lo]); hi = np.array([c.tm_hi, w.tm_hi])
    fig, ax = plt.subplots(figsize=(3.3, 1.65))
    ax.bar([0, 1], vals, color=[GREY, BLUE], width=0.62)
    ax.errorbar([0, 1], vals, yerr=[vals - lo, hi - vals], fmt='none', ecolor='black', capsize=3, lw=0.9)
    ax.axhline(0.5, color='black', ls=':', lw=0.9)
    ax.text(1.38, 0.505, 'chance', fontsize=6.5, va='bottom')
    for x, v, l, h in zip([0, 1], vals, lo, hi):
        ax.text(x, h + 0.018, f'{v:.3f}\n[{l:.3f}, {h:.3f}]', ha='center', fontsize=6.5)
    ax.set(xticks=[0, 1], xticklabels=['Logistic chain v1\n(baseline)', 'PhotonDistill2\n(shipped)'], ylim=(0.38, 1.0),
           ylabel='Time-matched balanced acc.')
    save(fig, 'fig_bar.pdf')


def fig_reliability():
    d = pd.read_csv(os.path.join(RES, 'scores', 'distill2__L0.csv'))
    y = d.y.to_numpy(int); pred = d.pred.to_numpy(int); score = d.score.to_numpy(float)
    fig, axs = plt.subplots(1, 2, figsize=(4.6, 1.75))
    ax = axs[0]
    bins = np.linspace(0, 1, 11); inds = np.digitize(score, bins, right=True); pts = []
    for k in range(1, 11):
        m = inds == k
        if m.sum() >= 20:
            pts.append((score[m].mean(), y[m].mean()))
    ax.plot([0, 1], [0, 1], ls=':', color='black', lw=0.9)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', ms=3, lw=1.1, color=BLUE)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Model score (bin mean)', ylabel='Share hypoxic', title='(a) Reliability')
    ax = axs[1]
    cm = np.array([[((y == 0) & (pred == 0)).sum(), ((y == 0) & (pred == 1)).sum()], [((y == 1) & (pred == 0)).sum(), ((y == 1) & (pred == 1)).sum()]])
    ax.imshow(cm / cm.sum(), cmap='Blues', vmin=0, vmax=0.55)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]}\n({cm[i, j] / cm[i].sum():.2f})', ha='center', va='center', fontsize=7,
                    color='white' if cm[i, j] / cm.sum() > 0.28 else 'black')
    ax.set(xticks=[0, 1], xticklabels=['Normal', 'Low'], yticks=[0, 1], yticklabels=['Normal', 'Low'],
           xlabel='Forced decision', ylabel='Reference', title='(b) Confusion')
    fig.tight_layout(w_pad=1.4)
    save(fig, 'fig_reliability.pdf')


def fig_gain(t):
    levels, labels = ['4', '5', 'X1'], ['L4 (sim.)', 'L5 (sim.)', 'X1 (out of family)']
    rows = [row(t, 'distill2', lv) for lv in levels]
    vals = np.array([r.diff_vs_chain_v1 for r in rows]); lo = np.array([r.diff_lo for r in rows]); hi = np.array([r.diff_hi for r in rows])
    fig, ax = plt.subplots(figsize=(4.4, 1.9))
    x = np.arange(3); ax.axhline(0, color='black', lw=0.8)
    ax.errorbar(x, vals, yerr=[vals - lo, hi - vals], fmt='o', ms=4, capsize=3, lw=1.1, color=BLUE)
    for xi, v, l, h, r in zip(x, vals, lo, hi, rows):
        ax.text(xi, h + 0.025, f'{v:+.3f}\n[{l:+.3f}, {h:+.3f}]\n{int(r.n_people_improved)}/{int(r.n_people_compared)} better', ha='center', fontsize=6.5)
    ax.set(xticks=x, xticklabels=labels, ylabel='Paired TM gain vs chain', ylim=(min(0, lo.min() - 0.05), hi.max() + 0.15))
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    save(fig, 'fig_stress_gain.pdf')


def main():
    t = table()
    fig_bar(t)
    fig_reliability()
    fig_gain(t)


if __name__ == '__main__':
    main()
