"""Figures for the PhotonTwin / FlashGap / OxyTrack comparison, drawn only from results/photon/TABLE.csv and STRESS.csv.

    python scripts/make_photon_figs.py                          # all three figures, grouped layout, architecture of the shipped PhotonDistill v2 (--winner distill2)
    python scripts/make_photon_figs.py --winner distill         # the round-2 figures (PhotonDistill marked)
    python scripts/make_photon_figs.py --winner twin_gate --mark-winner  # the round-1 layout (twin_gate was the round-1 decision, Amendment 6)
    python scripts/make_photon_figs.py results stress           # a subset: results | stress | architecture
    python scripts/make_photon_figs.py --all-variants           # stress curves also for ablations and controls

Outputs (docs/figures/):
    photon_results_ci.png     forest plot of L0 time-matched balanced accuracy with person-bootstrap 95 % CIs, baselines greyed (key models; --all-variants lists every file)
    photon_stress_curve.png   (a) TM bal. acc. vs simulated distant-flash level with CI bands, (b) answered accuracy, (c) coverage (chain_v1, twin_gate,
                              twin_inverse_noresid, ctl_dc_lr, oxytrack, flashgap; --all-variants adds the rest)
    photon_architecture.png   block diagram of the model chosen with --winner (twin_gate | twin_inverse | flashgap | oxytrack)

Column names are read from the CSV header (tm_bacc, tm_lo, tm_hi, acc_ans, coverage, ...), nothing is recomputed. The stress levels are
a simulation (python/oxydrop_ml/photon/stress.py), not measurements of any phone. The architecture drawing is a schematic, not data.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results', 'photon')
FIG = os.path.join(ROOT, 'docs', 'figures')
BLUE, ORANGE, GREEN, VERM, GREY, PURPLE, SKY = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#7F7F7F', '#CC79A7', '#56B4E9'
DARK, LIGHT = '#444444', '#BBBBBB'
plt.rcParams.update({'font.size': 10.5, 'axes.titlesize': 11.5, 'axes.labelsize': 10.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'savefig.dpi': 200, 'font.family': 'DejaVu Sans', 'legend.frameon': False})
NOTE = 'Research prototype, not a medical device. Stress levels are a simulation of a distant flash, not measurements of any phone.'

BASELINES = {'chain_v1': 'Logistic chain v1 (reference)', 'chain_v1_nestedC': 'Chain v1, C by nested CV', 'hybrid_final': 'Hybrid, per-person selected (nested)',
             'cnn_full': 'CNN alone (3-seed mean)'}
BASE_STYLE = {'chain_v1': '#222222', 'chain_v1_nestedC': '#6B6B6B', 'hybrid_final': '#8F8F8F', 'cnn_full': '#B0B0B0'}
BROWN = '#8C564B'
RED, TEAL, WINE, OLIVE = '#C0392B', '#44AA99', '#882255', '#117733'
FAMILIES = {'twin_gate': ('PhotonTwin gate', PURPLE), 'twin_inverse': ('PhotonTwin-Inverse', BLUE), 'flashgap': ('FlashGap', ORANGE), 'oxytrack': ('OxyTrack', GREEN),
            'twin_chain': ('PhotonTwin + chain', SKY), 'ctl': ('Control', BROWN),
            'distill2': ('PhotonDistill v2', RED), 'distill': ('PhotonDistill', '#E8838A'), 'multida': ('MultiDA', SKY), 'photonnet_xl': ('PhotonNet-XL', '#7FAF3F'),
            'photonnet': ('PhotonNet', OLIVE), 'oxyssl': ('OxySSL', WINE), 'oxyseq': ('OxySeq', TEAL)}
PRETTY = {'twin_gate': 'PhotonTwin gate (shipped, post hoc)', 'twin_inverse_noresid': 'PhotonTwin-Inverse, physics path only', 'ctl_dc_lr': 'Control: 3-number DC colour LR',
          'ctl_dc_ror_lr': 'Control: DC + ratio-of-ratios LR', 'ctl_dc_hr_lr': 'Control: DC + heart-rate LR', 'flashgap_gate': 'FlashGap gate (post hoc)',
          'oxytrack_nosnr': 'OxyTrack, no SNR weighting', 'oxytrack_ema': 'chain v1 + causal EMA', 'flashgap_noaug': 'FlashGap, no augmentation',
          'distill': 'PhotonDistill (round 2)', 'distill_nokd': 'PhotonDistill, no teachers (ablation)', 'distill_v1': 'PhotonDistill v1 (before the post hoc grid)',
          'photonnet': 'PhotonNet (null fails)', 'photonnet_nophys': 'PhotonNet, no physics layer', 'oxyssl': 'OxySSL (null fails)', 'oxyseq': 'OxySeq',
          'oxyseq_notta': 'OxySeq, no test-time adaptation', 'distill_null': 'PhotonDistill null (draw 0 of 3)', 'photonnet_null': 'PhotonNet null (draw 0 of 3)',
          'oxyssl_null': 'OxySSL null (draw 0 of 3)', 'oxyseq_null': 'OxySeq null', 'oxyseq_blank': 'OxySeq blank',
          'distill2': 'PhotonDistill v2', 'multida': 'MultiDA', 'photonnet_xl': 'PhotonNet-XL', 'distill2_null': 'PhotonDistill v2 null (draw 0 of 3)',
          'multida_null': 'MultiDA null (draw 0 of 3)', 'photonnet_xl_null': 'PhotonNet-XL null (draw 0 of 3)', 'multida_hofonly': 'MultiDA, Hoffman only (ablation)'}
ROUND1 = ['twin_gate', 'twin_inverse', 'flashgap', 'oxytrack']
ROUND2 = ['distill', 'photonnet', 'oxyssl', 'oxyseq']
ROUND3 = ['distill2', 'multida', 'photonnet_xl']          # round-3 models with score files in TABLE.csv at the 20:22 CT lock (ssl3: none; ens3 landed later, no nulls)
CANDIDATES = ROUND1 + ROUND2 + ROUND3
SHIPPED_LAYOUT = ('distill', 'distill2')
FOREST_MODELS = ['chain_v1', 'chain_v1_nestedC', 'hybrid_final', 'cnn_full', 'twin_gate', 'twin_inverse', 'twin_inverse_noresid', 'flashgap', 'flashgap_gate', 'flashgap_noaug', 'oxytrack',
                 'oxytrack_nosnr', 'oxytrack_ema', 'twin_chain', 'ctl_dc_lr', 'twin_inverse_null', 'flashgap_null', 'oxytrack_blank', 'twin_gate_null']
STRESS_MODELS = ['chain_v1', 'twin_gate', 'twin_inverse_noresid', 'ctl_dc_lr', 'oxytrack', 'flashgap']
# round-2 layout (--winner distill): grouped forest of every round-1 and round-2 model, stress curves of the trained models
FOREST_GROUPS = [('Baselines', ['chain_v1', 'chain_v1_nestedC', 'hybrid_final', 'cnn_full']),
                 ('Round 3: trained candidates (designed after rounds 1-2 outer results, Amendment 8)', ['distill2', 'multida', 'photonnet_xl']),
                 ('Round 2: trained end-to-end candidates (designed after round-1 results, Amendment 7)', ['distill', 'oxyseq', 'photonnet', 'oxyssl']),
                 ('Round 2: ablations', ['distill_v1', 'distill_nokd', 'photonnet_nophys', 'oxyseq_notta']),
                 ('Round 1 candidates (Amendment 6)', ['twin_gate', 'oxytrack', 'twin_inverse', 'flashgap', 'flashgap_gate']),
                 ('Controls', ['ctl_dc_lr', 'twin_inverse_noresid']),
                 ('Null / blank controls (single draws)', ['distill2_null', 'multida_null', 'photonnet_xl_null', 'distill_null', 'oxyseq_null', 'oxyseq_blank', 'photonnet_null', 'oxyssl_null'])]
STRESS_MODELS_R2 = ['chain_v1', 'distill2', 'distill', 'multida', 'photonnet_xl', 'photonnet', 'oxyssl', 'oxyseq', 'ctl_dc_lr']
STRESS_STYLE = {'twin_inverse_noresid': (BLUE, '-'), 'ctl_dc_lr': (BROWN, '--')}
REFERENCE = 'chain_v1'


# ----------------------------------------------------------------------------------------------------------------------------- data
def load():
    t = pd.read_csv(os.path.join(RES, 'TABLE.csv'), dtype={'level': str})
    s = pd.read_csv(os.path.join(RES, 'STRESS.csv'), dtype={'level': str})
    return t, s


def family_of(model):
    for k in FAMILIES:
        if model == k or model.startswith(k + '_'):
            return k
    return None


def is_control(model):
    return model.endswith('_null') or model.endswith('_blank') or '_null' in model or '_blank' in model


def pretty(model):
    if model in PRETTY:
        return PRETTY[model]
    if model in BASELINES:
        return BASELINES[model]
    fam = family_of(model)
    if fam is None:
        return model
    base = FAMILIES[fam][0]
    rest = model[len(fam):].lstrip('_')
    return base if not rest else f'{base} [{rest}]'


def kind(model):
    if model in BASELINES:
        return 'baseline'
    if is_control(model):
        return 'control'
    if model in CANDIDATES or model in ('ctl_dc_lr',):
        return 'candidate'
    return 'variant'


def style(model, winner=None):
    """colour, marker face, alpha, linewidth"""
    k = kind(model)
    if k == 'baseline':
        return BASE_STYLE[model], BASE_STYLE[model], 0.9, 1.4
    fam = family_of(model)
    if winner in SHIPPED_LAYOUT and model in ROUND1:
        return FAMILIES[fam][1], 'white', 0.8, 1.3
    col = FAMILIES[fam][1] if fam else GREY
    if model in STRESS_STYLE:
        col = STRESS_STYLE[model][0]
    if k == 'candidate':
        return col, col, 1.0, 2.4 if model == winner else 1.8
    return col, 'white', 0.75, 1.1


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, name)
    fig.savefig(p, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', os.path.relpath(p, ROOT))


# ------------------------------------------------------------------------------------------------------------------------- 1. forest
def fig_results(winner=None, all_variants=False):
    t, _ = load()
    d = t[t['level'] == '0'].copy()
    ref = d[d['model'] == REFERENCE]
    if all_variants:
        order_key = {'baseline': 0, 'candidate': 1, 'variant': 2, 'control': 3}
        d['k'] = d['model'].map(kind)
        d['ko'] = d['k'].map(order_key)
        d = d.sort_values(['ko', 'model']).reset_index(drop=True)
    else:
        d = d[d['model'].isin(FOREST_MODELS)].copy()
        d['ko'] = d['model'].map(FOREST_MODELS.index)
        d = d.sort_values('ko').reset_index(drop=True)
    n = len(d)
    fig, ax = plt.subplots(figsize=(11.5, 0.42 * n + 2.3))
    ys = np.arange(n)[::-1]
    if len(ref):
        r = ref.iloc[0]
        ax.axvspan(r['tm_lo'], r['tm_hi'], color='#DDDDDD', alpha=0.45, lw=0, zorder=0, label=f'chain_v1 95 % CI [{r["tm_lo"]:.3f}, {r["tm_hi"]:.3f}]')
        ax.axvline(r['tm_bacc'], color='#222222', lw=1.3, ls='--', zorder=1, label=f'chain_v1 = {r["tm_bacc"]:.3f}')
    ax.axvline(0.5, color=VERM, lw=1.0, ls=':', zorder=1, label='chance = 0.50')
    for y, (_, row) in zip(ys, d.iterrows()):
        col, face, alpha, lw = style(row['model'], winner)
        ax.errorbar(row['tm_bacc'], y, xerr=[[row['tm_bacc'] - row['tm_lo']], [row['tm_hi'] - row['tm_bacc']]], fmt='o' if kind(row['model']) != 'control' else 's',
                    color=col, mfc=face, mec=col, ms=7.5, elinewidth=lw, capsize=3.5, alpha=alpha, zorder=3)
        txt = f'{row["tm_bacc"]:.3f} [{row["tm_lo"]:.3f}, {row["tm_hi"]:.3f}]'
        v = row.get('verdict')
        if isinstance(v, str) and v != 'reference' and kind(row['model']) != 'control':
            txt += f'  {v}'
            if pd.notna(row.get('diff_vs_chain_v1')) and row.get('n_people_compared', 0) > 0:
                txt += f' ({row["diff_vs_chain_v1"]:+.3f})'
            elif row['model'] == winner:
                txt += ' (= chain_v1 at L0)'
        if isinstance(row.get('null_check'), str) and row['null_check'].startswith('FLAG'):
            txt += '  FLAG: null above 0.55'
        ax.text(1.005, y, txt, transform=ax.get_yaxis_transform(), va='center', fontsize=8.6, color='#222' if kind(row['model']) != 'baseline' else '#555')
    ax.set_yticks(ys)
    labels = [pretty(m).replace(' (shipped, post hoc)', '') + ('  (shipped)' if m == winner else '') for m in d['model']]
    ax.set_yticklabels(labels)
    for tl, m in zip(ax.get_yticklabels(), d['model']):
        tl.set_color(style(m, winner)[0] if kind(m) != 'baseline' else '#555555')
        if m == winner:
            tl.set_fontweight('bold')
    ax.set_xlim(0.20, 0.95)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel('Time-matched balanced accuracy, clean L0 (Hoffman, leave-one-person-out), 95 % person-bootstrap CI')
    ax.set_title('No photon model beats chain_v1 on clean data: every paired interval to chain_v1 includes 0 or lies below it', loc='left', fontsize=11)
    ax.grid(axis='y', alpha=0)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, lab, loc='lower left', bbox_to_anchor=(0.0, 0.0), fontsize=8.6)
    nf = os.path.join(RES, 'NULLS.csv')
    nulls = pd.read_csv(nf).tm_bacc.values if os.path.exists(nf) else None
    ntxt = f'chain_v1 own null, {len(nulls)} permutation draws: mean {nulls.mean():.2f}, SD {nulls.std(ddof=1):.2f}' if nulls is not None else 'single null draws are noisy'
    ax.text(0.0, -0.075 - 0.4 / max(n, 1), 'Baselines in grey. Open markers = ablations and controls, squares = null / blank controls (a single null draw near 0.50 is expected; FLAG = above 0.55).\n'
            f'Chain-like models share chain_v1\'s own null noise ({ntxt}; see results/photon/WINNER.md). The shipped gate is identical to chain_v1 on clean data.\n'
            'hybrid_final and cnn_full exist at L0 only (no leave-one-person-out checkpoints under stress). Six people, one dark-skinned (n = 1): no skin-tone claim.\n' + NOTE,
            transform=ax.transAxes, fontsize=8, color='#555', va='top')
    save(fig, 'photon_results_ci.png')


# ------------------------------------------------------------------------------------------------------------------------- 2. stress
def fig_stress(winner=None, all_variants=False):
    _, s = load()
    levels = [str(i) for i in range(6)]
    xpos = {**{lv: int(lv) for lv in levels}, 'X1': 6.6}
    models = [m for m in STRESS_MODELS if m in set(s['model'])]
    if all_variants:
        models += sorted(m for m in s['model'].unique() if m not in models and not is_control(m) and len(s[(s['model'] == m) & (s['level'] == 'X1')]))
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), gridspec_kw={'width_ratios': [1.35, 1, 1]})
    axa, axb, axc = axes
    d_rho = s.drop_duplicates('level').set_index('level')['d_rho_mm'].to_dict() if 'd_rho_mm' in s.columns else {}
    for m in models:
        sub = s[s['model'] == m]
        col, face, alpha, lw = style(m, winner)
        face = col
        alpha = 1.0
        ls = STRESS_STYLE.get(m, (None, '-'))[1]
        if m == REFERENCE:
            col, lw = '#222222', 2.0
            face = col
        if m == winner:
            lw = 3.0
        lab = pretty(m).replace(' (shipped, post hoc)', '') + ('  (shipped)' if m == winner else '')
        main = sub[sub['level'].isin(levels)].copy()
        main['x'] = main['level'].map(xpos)
        main = main.sort_values('x')
        if len(main) >= 2:
            axa.fill_between(main['x'], main['tm_lo'], main['tm_hi'], color=col, alpha=0.16 if m in (REFERENCE, winner) else 0.06, lw=0)
        axa.plot(main['x'], main['tm_bacc'], ls=ls, color=col, lw=lw, marker='o', ms=5, mfc=face, alpha=alpha, label=lab, zorder=4 if m == winner else 3)
        x1 = sub[sub['level'] == 'X1']
        if len(x1):
            r = x1.iloc[0]
            axa.errorbar([xpos['X1'] + 0.13 * (models.index(m) - (len(models) - 1) / 2)], [r['tm_bacc']], yerr=[[r['tm_bacc'] - r['tm_lo']], [r['tm_hi'] - r['tm_bacc']]], fmt='D', color=col, mfc=face, ms=7, capsize=3,
                         elinewidth=lw * 0.7, alpha=alpha)
        for ax_, c in ((axb, 'acc_ans'), (axc, 'coverage')):
            mm = sub[sub['level'].isin(levels)].copy()
            mm['x'] = mm['level'].map(xpos)
            mm = mm.sort_values('x')
            ax_.plot(mm['x'], mm[c], ls=ls, color=col, lw=lw, marker='o', ms=4.5, mfc=face, alpha=alpha, zorder=4 if m == winner else 3)
            xx = sub[sub['level'] == 'X1']
            if len(xx) and pd.notna(xx.iloc[0][c]):
                ax_.plot([xpos['X1']], [xx.iloc[0][c]], marker='D', color=col, mfc=face, ms=6, alpha=alpha)
    ticks = [0, 1, 2, 3, 4, 5, xpos['X1']]
    tl = [f'{lv}\n+{int(float(d_rho.get(lv, 2 * int(lv))))} mm' for lv in levels] + ['X1\nout-of-\nfamily']
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xticklabels(tl, fontsize=8.3)
        ax.axvline(5.8, color='#999', lw=0.8, ls='-')
        ax.set_xlim(-0.3, 7.1)
        ax.set_xlabel('Simulated flash-to-lens offset d_rho (level)')
    axa.axhline(0.5, color=VERM, lw=1, ls=':')
    axa.text(-0.25, 0.502, 'chance', color=VERM, fontsize=8, ha='left', va='bottom')
    axa.set_ylabel('TM balanced accuracy (band = 95 % person CI)')
    axa.set_ylim(0.38, 0.95)
    axa.set_title('(a) Accuracy of the forced decision against a simulated distant flash', loc='left', fontsize=10.5)
    axa.legend(fontsize=8.4, loc='upper right')
    axb.axhline(0.9, color='#888', lw=0.8, ls='--')
    axb.text(7.05, 0.905, 'target 0.90', fontsize=7.5, color='#666', ha='right', va='bottom')
    axb.set_ylim(0.3, 1.03)
    axb.set_ylabel('Accuracy on the windows the model answers')
    axb.set_title('(b) Answered accuracy (own abstention)', loc='left', fontsize=10.5)
    axb.text(0.5, 0.04, 'a line stops where the model answers nothing (L5);\ntwin_gate at L4 answers 0.5 % of windows (a handful)', transform=axb.transAxes, ha='center', fontsize=8, color='#555')
    axa.text(0.02, 0.03, 'twin_gate and the physics path are the same model at L4 and L5 (the gate routes every window to it)', transform=axa.transAxes, fontsize=8, color='#555')
    axc.set_ylim(-0.03, 1.03)
    axc.set_ylabel('Coverage (share of windows answered)')
    axc.set_title('(c) Coverage', loc='left', fontsize=10.5)
    fig.suptitle('Distant-flash stress test (simulation, only the held-out person is degraded, models not refit per level; diamond = out-of-family X1)', x=0.01, ha='left', fontsize=12, fontweight='bold')
    fig.text(0.01, -0.02, NOTE + '', fontsize=8, color='#555')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, 'photon_stress_curve.png')


# ------------------------------------------------------------------------------------------------------------------------ 3. architecture
class Diagram:
    def __init__(self, title, subtitle, figsize=(13, 6.6)):
        self.fig, self.ax = plt.subplots(figsize=figsize)
        ax = self.ax
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.grid(False)
        ax.text(0.0, 0.995, title, fontsize=13, fontweight='bold', va='top')
        ax.text(0.0, 0.945, subtitle, fontsize=9.5, va='top', color='#444')
        self.b = {}

    def box(self, key, x, y, w, h, text, fc='#EEF4FA', ec=BLUE, fs=9, bold=False, ls='-'):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', fc=fc, ec=ec, lw=1.5, ls=ls))
        self.ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.35)
        self.b[key] = (x, y, w, h)

    def side(self, key, where):
        x, y, w, h = self.b[key]
        return {'l': (x, y + h / 2), 'r': (x + w, y + h / 2), 't': (x + w / 2, y + h), 'b': (x + w / 2, y)}[where]

    def arrow(self, a, sa, b, sb, color='#444', lw=1.5, ls='-', label=None, rad=0.0, lx=0.0, ly=0.015):
        p0, p1 = self.side(a, sa), self.side(b, sb)
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=13, lw=lw, color=color, ls=ls, shrinkA=1, shrinkB=1,
                                          connectionstyle=f'arc3,rad={rad}'))
        if label:
            self.ax.text((p0[0] + p1[0]) / 2 + lx, (p0[1] + p1[1]) / 2 + ly, label, fontsize=8, color=color, ha='center', va='bottom', style='italic')

    def elbow(self, pts, color='#444', lw=1.5, ls='-', label=None, lpos=None, fs=8):
        """polyline through pts with an arrow head on the last segment"""
        xs, ys = zip(*pts[:-1])
        self.ax.plot(xs + (pts[-1][0],), ys + (pts[-1][1],), color=color, lw=lw, ls=ls, solid_capstyle='butt', zorder=1)
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=13, lw=lw, color=color, shrinkA=0, shrinkB=1))
        if label:
            self.ax.text(*lpos, label, fontsize=fs, color=color, ha='center', va='bottom', style='italic')

    def tag(self, x, y, text, color=GREY, fs=8.5):
        self.ax.text(x, y, text, fontsize=fs, color=color, style='italic', va='bottom')

    def done(self, name):
        self.ax.text(0.0, 0.0, NOTE.split(' Stress')[0] + ' Schematic of the model code in python/oxydrop_ml/photon/, not data.', fontsize=8, color='#555', va='bottom')
        save(self.fig, name)


CREAM, MINT, LAV, ROSE = '#FFF6E5', '#E8F5EE', '#F4ECF7', '#FBEAE6'


def arch_twin_gate():
    t, _ = load()

    def row(m, lv):
        r = t[(t['model'] == m) & (t['level'] == lv)]
        return r.iloc[0] if len(r) else None

    parts = []
    for lv in ('3', '4', '5'):
        r = row('twin_gate', lv)
        if r is not None and pd.notna(r['diff_vs_chain_v1']):
            parts.append(f'L{lv} {r["diff_vs_chain_v1"]:+.3f}')
    x1 = row('twin_gate', 'X1')
    l0 = row('twin_gate', '0')
    res = ('Simulated distant flash, TM bal. acc. minus chain_v1: ' + ', '.join(parts) + (f'; X1 {x1["diff_vs_chain_v1"]:+.3f} (tie)' if x1 is not None else '')
           + (f'. Clean L0 {l0["tm_bacc"]:.3f}, identical to chain_v1.' if l0 is not None else ''))
    d = Diagram('PhotonTwin gate (shipped): chain v1 when the pulse is clear, physics inversion when it is not',
                'Per window, the measured red-channel pulsatile SNR picks the path. Threshold 10 dB fixed a priori, not tuned. Post hoc design (after outer results were seen); ties chain v1 on clean data.',
                figsize=(13, 7.0))
    d.box('rgb', 0.00, 0.69, 0.15, 0.21, 'Phone camera\nper-frame ROI mean\nR, G, B (30 Hz,\nflash on)', CREAM, ORANGE, fs=8.8)
    d.box('snr', 0.20, 0.69, 0.18, 0.21, 'Red pulsatile SNR\nper 10 s window,\nlabel-free\n(pulse-band power vs\nout-of-band noise)', CREAM, ORANGE, fs=8.4)
    d.box('gate', 0.43, 0.69, 0.14, 0.21, 'SNR >= 10 dB ?\n(fixed a priori)', LAV, PURPLE, fs=9, bold=True)
    d.box('chain', 0.69, 0.69, 0.31, 0.21, 'Logistic chain v1\n(the shipped baseline)\nheart-rate rise, ratio-of-ratios,\npulse shape, each relative to the\nperson\'s own first minute;\nconformal rule decides "Unsure"', '#EEF4FA', BLUE, fs=8.2)
    d.arrow('rgb', 'r', 'snr', 'l')
    d.arrow('snr', 'r', 'gate', 'l')
    d.arrow('gate', 'r', 'chain', 'l', label='>= 10 dB:\nclear pulse', ly=0.012)
    gx = d.side('gate', 'b')[0]
    d.box('inv', 0.28, 0.36, 0.18, 0.24, 'PhotonTwin-Inverse\n(physics path only)\nbaseline-relative\nln DC, ln |AC|;\nGauss-Newton inversion\nthrough the differentiable\nband-integrated\ndiffusion optics model', LAV, PURPLE, fs=7.8, bold=False)
    d.box('lat', 0.50, 0.36, 0.17, 0.24, 'Physical latents\nSpO2 (saturation)\nblood volume\nmelanin\npulse swing\nflash-lens\ndistance rho', LAV, PURPLE, fs=8.2, bold=True)
    d.box('pabs', 0.71, 0.36, 0.19, 0.24, 'P(SpO2 < 90)\nfrom the saturation\nlatent, plus an\ninput-support gate:\nabstain if the signal\nis outside the support\nof training', '#EEF4FA', BLUE, fs=8.0)
    d.elbow([(gx, 0.69), (gx, 0.645), (0.37, 0.645), (0.37, 0.603)], PURPLE, label='< 10 dB: weak pulse', lpos=(0.435, 0.652), fs=8)
    d.arrow('inv', 'r', 'lat', 'l')
    d.arrow('lat', 'r', 'pabs', 'l')
    d.box('out', 0.30, 0.07, 0.42, 0.20, 'Output (three states)\nNormal vs your baseline\nPossible low oxygen\nUnsure, re-measure', MINT, GREEN, fs=9.2, bold=True)
    px = d.side('pabs', 'b')[0]
    d.elbow([(px, 0.36), (px, 0.21), (0.725, 0.21)])
    cx = 0.965
    d.elbow([(cx, 0.69), (cx, 0.12), (0.725, 0.12)])
    d.tag(0.00, 0.40, 'Abstention under stress comes\nfrom the input-support gate,\nnot from a posterior that\nwidens in weak light\n(it does not).', GREY, fs=8)
    d.tag(0.00, 0.17, 'Not claimed: a gain on clean\ndata (the gate is chain v1\nthere), a skin-tone result\n(n = 1 dark-skinned person),\nor behaviour on a real phone.', GREY, fs=8)
    d.tag(0.0, 0.035, res, GREY, fs=8.5)
    d.done('photon_architecture.png')


def arch_twin_inverse():
    d = Diagram('PhotonTwin-Inverse: infer the physical state of the finger, decode it with a differentiable optics model',
                'The flash-to-lens distance rho is a latent inferred from the signal, not assumed. Leave-one-person-out, every prior and scaler fitted inside the outer fold.')
    w, h, g = 0.15, 0.25, 0.02
    xs = [i * (w + g) for i in range(6)]
    y1 = 0.52
    d.box('rgb', xs[0], y1, w, h, 'Phone camera\nper-frame ROI mean\nR, G, B\n(30 Hz, flash on)', CREAM, ORANGE, fs=8.5)
    d.box('obs', xs[1], y1, w, h, 'Observables\nper 10 s window,\nbaseline-relative\nln DC, ln |AC| (R,G,B)\nln RoR RG, RB, GB\nperfusion index, SNR', CREAM, ORANGE, fs=8.2)
    d.box('enc', xs[2], y1, w, h, 'Encoder\nsmall neural net:\nobservables to the\nstate of the finger\n(window + first-\nminute baseline)', '#EEF4FA', BLUE, fs=8.5)
    d.box('lat', xs[3], y1, w, h, 'Physical latents\nSpO2 (saturation)\nblood volume\nmelanin, pulse swing\nflash-lens\ndistance rho', LAV, PURPLE, fs=8.5, bold=True)
    d.box('ren', xs[4], y1, w, h, 'PhotonTwin\nrenderer\ndifferentiable\nband-integrated\ndiffusion optics,\nphone spectral bands', LAV, PURPLE, fs=8.5, bold=True)
    d.box('rec', xs[5], y1, w, h, 'Reconstructed\nobservables\n(compared with\nthe measured ones)', CREAM, ORANGE, fs=8.5)
    for a, b in zip(['rgb', 'obs', 'enc', 'lat', 'ren'], ['obs', 'enc', 'lat', 'ren', 'rec']):
        d.arrow(a, 'r', b, 'l')
    top = y1 + h
    px0, px1 = d.side('rec', 't')[0], d.side('obs', 't')[0]
    d.elbow([(px0, top), (px0, top + 0.06), (px1, top + 0.06), (px1, top + 0.005)], VERM, ls='--', label='reconstruction likelihood (heteroscedastic)', lpos=((px0 + px1) / 2, top + 0.065))
    y2, h2 = 0.14, 0.22
    d.box('res', xs[1], y2, w, h2, 'Residual head\nheart-rate rise, chain\ndeltas (what optics\ncannot see); L2-\npenalised, share\nreported', '#EEF4FA', BLUE, fs=8.2)
    d.box('logit', xs[2], y2, w, h2, 'P(SpO2 < 90)\nlogit = physics path\n(saturation latent)\n+ residual', '#EEF4FA', BLUE, fs=8.5, bold=True)
    d.box('wid', xs[3], y2, w, h2, 'Posterior width\nof saturation:\nwidens when light\nis weak (distant\nflash)', LAV, PURPLE, fs=8.5)
    d.box('abs', xs[4], y2, w, h2, 'Abstention\nanswer only if width\nis below a threshold\nchosen by inner CV\non training people', '#EEF4FA', BLUE, fs=8.2)
    d.box('out', xs[5], y2, w, h2, 'Output\nNormal vs your\nbaseline / Possible\nlow oxygen / Unsure,\nre-measure', MINT, GREEN, fs=8.2, bold=True)
    d.arrow('lat', 'b', 'logit', 't', label='saturation', lx=-0.045)
    d.arrow('lat', 'b', 'wid', 't', label='width', lx=0.0)
    d.arrow('obs', 'b', 'res', 't')
    d.arrow('res', 'r', 'logit', 'l')
    d.arrow('wid', 'r', 'abs', 'l')
    lx, ax_ = d.side('logit', 'b')[0], d.side('abs', 'b')[0]
    d.elbow([(lx, y2), (lx, 0.095), (ax_, 0.095), (ax_, y2 - 0.003)])
    d.arrow('abs', 'r', 'out', 'l')
    d.tag(xs[4], 0.455, 'rho rises with the simulated flash offset:\nthe geometry-awareness check', PURPLE, fs=8)
    d.tag(0.0, 0.035, 'Controls: noresid (physics path only), null (other-person observables aligned to t), shifted-label run (>= 200 s).', GREY)
    d.done('photon_architecture.png')


def arch_flashgap():
    d = Diagram('FlashGap: learn to read a distant-flash signal, and say "unsure" when it cannot be read',
                'Physics-sampled degradation at training time only. At inference the classifier sees real features plus how much signal there is. Leave-one-person-out.')
    w, h, g = 0.172, 0.25, 0.035
    xs = [i * (w + g) for i in range(5)]
    y1, y2 = 0.53, 0.14
    d.tag(0.0, y1 + h + 0.015, 'Training (five clean people per fold)', GREY, fs=10)
    d.box('clean', xs[0], y1, w, h, 'Clean training\nrecordings\nper-frame RGB', CREAM, ORANGE, fs=8.8)
    d.box('aug', xs[1], y1, w + 0.02, h, 'Physics-sampled\ndistant-flash\naugmentation: d_rho\nU(0,12) mm, leak, noise,\nAE gain, channel kill\n(own RNG stream)', LAV, PURPLE, fs=8.2, bold=False)
    d.box('feat_t', xs[2] + 0.02, y1, w + 0.02, h, 'Features + SNR\n19 chain deltas + dHR\nper-channel SNR, PI,\nDC ratio, clipping,\nbeat fraction\nweights: clean 1,\naugmented 0.25', '#EEF4FA', BLUE, fs=8.2, ls='--')
    d.box('note', xs[3] + 0.04, y1, 2 * w + g - 0.04, h, 'Not used in training:\nthe stress levels L1-L5 and X1\n(augmentation seeds are\ndisjoint from the evaluation\n(level, seed) pairs)', '#F2F2F2', GREY, fs=8.2, ls='--')
    d.arrow('clean', 'r', 'aug', 'l')
    d.arrow('aug', 'r', 'feat_t', 'l')
    d.tag(0.0, y2 + h + 0.015, 'Inference (held-out person, real or degraded)', GREY, fs=10)
    d.box('rgb', xs[0], y2, w, h, 'Phone camera\nper-frame ROI mean\nR, G, B', CREAM, ORANGE, fs=8.8)
    d.box('feat', xs[1], y2, w, h, 'Features + SNR\n19 chain deltas + dHR\nper-channel SNR, PI,\nDC ratio, clipping,\nbeat fraction', '#EEF4FA', BLUE, fs=8.2)
    d.box('clf', xs[2], y2, w, h, 'Classifier\nlogistic regression\n(feature x SNR terms)\nor small LightGBM,\nnested inner CV', '#EEF4FA', BLUE, fs=8.2, bold=True)
    d.box('cp', xs[3], y2, w, h, 'Conformal risk\ncontrol: threshold\nfrom inner CV,\nanswered acc >= 0.90,\nconf from prob + SNR', LAV, PURPLE, fs=8.2, bold=True)
    d.box('out', xs[4], y2, w, h, 'Output\nNormal vs your\nbaseline / Possible\nlow oxygen / Unsure,\nre-measure', MINT, GREEN, fs=8.2, bold=True)
    for a, b in zip(['rgb', 'feat', 'clf', 'cp'], ['feat', 'clf', 'cp', 'out']):
        d.arrow(a, 'r', b, 'l')
    fx = d.side('clf', 't')[0]
    d.elbow([(d.side('feat_t', 'b')[0], y1), (d.side('feat_t', 'b')[0], (y1 + y2 + h) / 2), (fx, (y1 + y2 + h) / 2), (fx, y2 + h + 0.003)], label='fit', lpos=(fx - 0.07, (y1 + y2 + h) / 2 + 0.005))
    d.tag(0.0, 0.05, 'Controls: noaug (same features, no augmentation), nosnr (no SNR features), null. Stress X1 is never sampled by the augmentation.', GREY)
    d.done('photon_architecture.png')


def arch_oxytrack():
    d = Diagram('OxyTrack: a causal personal state-space tracker that leans on its prior when the light is weak',
                'Saturation is a slowly varying latent. Each window is a noisy observation weighted by its measured SNR. Window k uses windows <= k only.')
    w, h, g = 0.172, 0.25, 0.035
    xs = [i * (w + g) for i in range(5)]
    y1, y2, h2 = 0.50, 0.14, 0.22
    d.box('rgb', xs[0], y1, w, h, 'Phone camera\nper-frame ROI mean\nR, G, B', CREAM, ORANGE, fs=8.8)
    d.box('ev', xs[1], y1, w, h, 'Per-window evidence\n10 s window, 2 s hop\ndHR, chain deltas\n(projection),\nSNR of the window', CREAM, ORANGE, fs=8.2)
    d.box('em', xs[2], y1, w, h, 'Emission model\nweights pooled from\ntraining people +\nper-person offset and\nscale (label-free)', '#EEF4FA', BLUE, fs=8.2)
    d.box('kf', xs[3], y1, w, h, 'SNR-weighted\ncausal state-space\nfilter: observation\nnoise = f(SNR),\ndynamics prior from\ntraining trajectories', LAV, PURPLE, fs=8.2, bold=True)
    d.box('band', xs[4], y1, w, h, 'Posterior\nSpO2 mean and\n80 % band\nevery 2 s', '#EEF4FA', BLUE, fs=8.5)
    for a, b in zip(['rgb', 'ev', 'em', 'kf'], ['ev', 'em', 'kf', 'band']):
        d.arrow(a, 'r', b, 'l')
    x, y, ww, hh = d.b['kf']
    d.elbow([(x + ww * 0.75, y + hh), (x + ww * 0.75, y + hh + 0.05), (x + ww * 0.25, y + hh + 0.05), (x + ww * 0.25, y + hh + 0.003)], PURPLE,
            label='state s(k-1) to s(k)', lpos=(x + ww / 2, y + hh + 0.055))
    d.box('adapt', xs[2], y2, w, h2, 'Test-time adaptation\nfirst 60 s, then only on\nwindows with\nP(normoxic) > 0.95\n(no labels, causal EM)', '#F2F2F2', GREY, fs=8.2)
    d.box('p', xs[3], y2, w, h2, 'P(SpO2 < 90)\nfrom the posterior;\na wide band means\nlow confidence', '#EEF4FA', BLUE, fs=8.2, bold=True)
    d.box('abs', xs[4], y2, w, h2, 'Abstain if P is\nwithin 0.5 +- c\n(c from inner CV\non training people)', LAV, PURPLE, fs=8.2)
    d.box('out', xs[0], y2, w * 2 + g, h2, 'Output (three states)\nNormal vs your baseline /\nPossible low oxygen /\nUnsure, re-measure', MINT, GREEN, fs=9, bold=True)
    d.arrow('adapt', 't', 'em', 'b', ls='--', color=GREY, label='update', lx=0.03, ly=0.0)
    d.arrow('kf', 'b', 'p', 't')
    d.arrow('p', 'r', 'abs', 'l')
    ax_, ox = d.side('abs', 'b')[0], d.side('out', 'b')[0]
    d.elbow([(ax_, y2), (ax_, 0.095), (ox, 0.095), (ox, y2 - 0.003)])
    d.tag(0.0, 0.035, 'Controls: ema (chain v1 probability with a causal moving average), noadapt, nosnr, null. A gain over ema would be more than smoothing.', GREY)
    d.done('photon_architecture.png')


# ------------------------------------------------------------------------------------------------------- round-2 layout (--winner distill)
def _row(t, m, lv):
    r = t[(t['model'] == m) & (t['level'] == lv)]
    return r.iloc[0] if len(r) else None


def _ml_ref():
    """Reference numbers of the earlier pipeline from results/ml (different bootstrap from results/photon): shipped pipeline R and CNN (MODEL.md)."""
    out = []
    try:
        hy = pd.read_csv(os.path.join(ROOT, 'results', 'ml', 'hybrid_p1_final.csv')).set_index('model')
        r = hy.loc['default_R']
        out.append(('shipped pipeline R (optimistic: per-person rule chosen with all six people)', r['tm_bacc'], r['ci_lo'], r['ci_hi']))
    except Exception:
        pass
    try:
        ab = pd.read_csv(os.path.join(ROOT, 'results', 'ml', 'ablation_core.csv'))
        r = ab[(ab['variant'] == 'full') & (ab['p23_kind'] == 'p23')].iloc[0]
        out.append(('CNN alone, MODEL.md (3 seeds)', r['p1_tm_bacc'], r['p1_tm_bacc_lo'], r['p1_tm_bacc_hi']))
    except Exception:
        pass
    return out


def fig_results_r2(winner='distill2'):
    t, _ = load()
    d = t[t['level'] == '0'].set_index('model')
    ref = d.loc[REFERENCE]
    rows = []                                                    # (kind, label/model)
    for title, ms in FOREST_GROUPS:
        ms = [m for m in ms if m in d.index]
        if ms:
            rows.append(('h', title))
            rows += [('m', m) for m in ms]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(12.5, 0.36 * n + 2.6))
    ys = np.arange(n)[::-1]
    ax.axvspan(ref['tm_lo'], ref['tm_hi'], color='#DDDDDD', alpha=0.45, lw=0, zorder=0, label=f'chain_v1 95 % CI [{ref["tm_lo"]:.3f}, {ref["tm_hi"]:.3f}]')
    ax.axvline(ref['tm_bacc'], color='#222222', lw=1.3, ls='--', zorder=1, label=f'chain_v1 = {ref["tm_bacc"]:.3f}')
    ax.axvline(0.5, color='#999999', lw=1.0, ls=':', zorder=1, label='chance = 0.50')
    labels, colors, weights = [], [], []
    for y, (k, m) in zip(ys, rows):
        if k == 'h':
            ax.text(0.205, y, m, fontsize=9.2, fontweight='bold', va='center', color='#333')
            labels.append(''); colors.append('#333'); weights.append('normal')
            continue
        row = d.loc[m]
        kd = 'control' if is_control(m) else ('baseline' if m in BASELINES else ('candidate' if m in CANDIDATES or m in ('ctl_dc_lr', 'twin_inverse_noresid') else 'variant'))
        fam = family_of(m)
        col = BASE_STYLE.get(m) or (FAMILIES[fam][1] if fam else GREY)
        if m in STRESS_STYLE:
            col = STRESS_STYLE[m][0]
        face = col if kd in ('baseline', 'candidate') and m not in ROUND1 and not (winner == 'distill2' and m in ROUND2) else 'white'
        lw = 2.6 if m == winner else 1.5
        ax.errorbar(row['tm_bacc'], y, xerr=[[row['tm_bacc'] - row['tm_lo']], [row['tm_hi'] - row['tm_bacc']]], fmt='s' if kd == 'control' else ('*' if m == winner else 'o'),
                    color=col, mfc=face, mec=col, ms=13 if m == winner else 7, elinewidth=lw, capsize=3.5, zorder=3)
        txt = f'{row["tm_bacc"]:.3f} [{row["tm_lo"]:.3f}, {row["tm_hi"]:.3f}]'
        if m != REFERENCE and kd != 'control' and pd.notna(row.get('diff_vs_chain_v1')) and row.get('n_people_compared', 0) > 0:
            txt += f'   {row["diff_vs_chain_v1"]:+.3f} [{row["diff_lo"]:+.3f}, {row["diff_hi"]:+.3f}] {row["verdict"]}'
        elif m == 'twin_gate':
            txt += '   = chain_v1 at L0 (gate)'
        if m in ('photonnet', 'oxyssl'):
            txt += ', null mean > 0.55'
        ax.text(1.005, y, txt, transform=ax.get_yaxis_transform(), va='center', fontsize=8.4, color='#222' if kd != 'baseline' else '#555',
                fontweight='bold' if m == winner else 'normal')
        lab = 'PhotonTwin gate (round-1 decision, post hoc)' if m == 'twin_gate' else ('PhotonDistill (round-2 winner, replaced)' if (m == 'distill' and winner == 'distill2') else pretty(m))
        labels.append(lab + ('  [SHIPPED]' if m == winner else ''))
        colors.append(col if kd != 'baseline' else '#555555'); weights.append('bold' if m == winner else 'normal')
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    for tl, c, w in zip(ax.get_yticklabels(), colors, weights):
        tl.set_color(c); tl.set_fontweight(w)
    ax.set_xlim(0.20, 0.95)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel('Time-matched balanced accuracy, clean L0 (Hoffman, leave-one-person-out), 95 % person-bootstrap CI')
    w = d.loc[winner]
    ax.text(1.005, n - 0.2, 'TM [95 % CI]   paired diff vs chain_v1 [95 % CI] verdict', transform=ax.get_yaxis_transform(), fontsize=8.4, color='#555', va='bottom')
    vb = {'tie': 'ties it', 'loss': 'loses to it', 'win': 'is above it'}.get(str(w['verdict']), str(w['verdict']))
    ax.set_title(f'Clean light: no model beats chain_v1; the shipped trained model {pretty(winner).replace(" student", "")} {vb}: {w["diff_vs_chain_v1"]:+.3f} '
                 f'[{w["diff_lo"]:+.3f}, {w["diff_hi"]:+.3f}], {int(w["n_people_improved"])}/{int(w["n_people_compared"])} people better', loc='left', fontsize=11, pad=16)
    ax.grid(axis='y', alpha=0)
    ax.legend(loc='lower right', fontsize=8.4, frameon=True, facecolor='white', edgecolor='#DDDDDD', framealpha=1.0)
    refs = '; '.join(f'{lab} {v:.3f}' + (f' [{lo:.3f}, {hi:.3f}]' if pd.notna(lo) else '') for lab, v, lo, hi in _ml_ref())
    ax.text(0.0, -0.06 - 0.5 / max(n, 1),
            ('Filled markers: round-3 candidates and baselines; open markers: round-1 and round-2 models and ablations; ' if winner == 'distill2' else 'Filled markers: candidates and baselines; open markers: round-1 models and ablations; ')
            + 'squares: null / blank controls (single draws; the rule uses the mean of 3 draws).\n'
            'Round-2 models were designed after the round-1 outer results were seen (PhotonDistill tuned after its v1 outer result); round-3 models after rounds 1-2 (Amendment 8).\n'
            'All L0 numbers on the same six people. Not shown: ssl3 (no score file) and ens3 (3-model stack, landed after the 20:22 CT lock, no null controls).\n'
            + (f'From results/ml (other bootstrap, not on this harness): {refs}.\n' if refs else '')
            + 'Six people, Nexus 6P recordings, one dark-skinned person (no skin-tone claim). ' + NOTE.split(' Stress')[0],
            transform=ax.transAxes, fontsize=8, color='#555', va='top')
    save(fig, 'photon_results_ci.png')


def fig_stress_r2(winner='distill2'):
    _, s = load()
    levels = [str(i) for i in range(6)]
    xpos = {**{lv: int(lv) for lv in levels}, 'X1': 6.6}
    models = [m for m in STRESS_MODELS_R2 if m in set(s['model'])]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), gridspec_kw={'width_ratios': [1.4, 1, 1]})
    axa, axb, axc = axes
    d_rho = s.drop_duplicates('level').set_index('level')['d_rho_mm'].to_dict() if 'd_rho_mm' in s.columns else {}
    for i, m in enumerate(models):
        sub = s[s['model'] == m]
        fam = family_of(m)
        col = '#222222' if m == REFERENCE else (STRESS_STYLE.get(m, (None,))[0] or (FAMILIES[fam][1] if fam else GREY))
        ls = STRESS_STYLE.get(m, (None, '-'))[1]
        lw = 3.0 if m == winner else (2.0 if m == REFERENCE else 1.5)
        if winner == 'distill2' and m in ROUND2:
            lw = 1.1
        lab = pretty(m) + ('  [SHIPPED]' if m == winner else '')
        main = sub[sub['level'].isin(levels)].copy()
        main['x'] = main['level'].map(xpos)
        main = main.sort_values('x')
        if m in (REFERENCE, winner) or winner != 'distill2':          # with 9 models, CI bands only for the reference and the shipped model
            axa.fill_between(main['x'], main['tm_lo'], main['tm_hi'], color=col, alpha=0.18 if m in (REFERENCE, winner) else 0.07, lw=0)
        axa.plot(main['x'], main['tm_bacc'], ls=ls, color=col, lw=lw, marker='o', ms=5, label=lab, zorder=5 if m == winner else 3)
        x1 = sub[sub['level'] == 'X1']
        dx = 0.11 * (i - (len(models) - 1) / 2)
        if len(x1):
            r = x1.iloc[0]
            axa.errorbar([xpos['X1'] + dx], [r['tm_bacc']], yerr=[[r['tm_bacc'] - r['tm_lo']], [r['tm_hi'] - r['tm_bacc']]], fmt='D', color=col, ms=7 if m == winner else 5.5,
                         capsize=3, elinewidth=lw * 0.7, zorder=5 if m == winner else 3)
        for ax_, c in ((axb, 'acc_ans'), (axc, 'coverage')):
            ax_.plot(main['x'], main[c], ls=ls, color=col, lw=lw, marker='o', ms=4.5, zorder=5 if m == winner else 3)
            if len(x1) and pd.notna(x1.iloc[0][c]):
                ax_.plot([xpos['X1'] + dx], [x1.iloc[0][c]], marker='D', color=col, ms=6.5 if m == winner else 5, ls='none')
    ticks = [0, 1, 2, 3, 4, 5, xpos['X1']]
    tl = [f'{lv}\n+{int(float(d_rho.get(lv, 2 * int(lv))))} mm' for lv in levels] + ['X1\nout-of-\nfamily']
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xticklabels(tl, fontsize=8.3)
        ax.axvline(5.8, color='#999', lw=0.8, ls='-')
        ax.set_xlim(-0.3, 7.1)
        ax.set_xlabel('Simulated flash-to-lens offset d_rho (level)')
    axa.axhline(0.5, color='#999999', lw=1, ls=':')
    axa.text(-0.25, 0.502, 'chance', color='#777', fontsize=8, ha='left', va='bottom')
    axa.set_ylabel('TM balanced accuracy (band = 95 % person CI)')
    if winner == 'distill2':
        axa.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        axa.text(0.99, 0.015, 'bands: chain_v1 and the shipped model only', transform=axa.transAxes, ha='right', fontsize=7.8, color='#666')
    axa.set_ylim(0.38, 1.06 if winner == 'distill2' else 0.95)
    axa.set_title('(a) Accuracy of the forced decision (every window)', loc='left', fontsize=10.5)
    axa.legend(fontsize=8.2, loc='upper right', ncol=2)
    t, _ = load()
    wins = []
    for lv in ('3', '4', '5', 'X1'):
        r = _row(t, winner, lv)
        if r is not None:
            wins.append(f'{"L" + lv if lv != "X1" else "X1"} {r["diff_vs_chain_v1"]:+.3f} [{r["diff_lo"]:+.3f}, {r["diff_hi"]:+.3f}] {r["verdict"]}')
    wins_txt = f'{pretty(winner).replace(" student", "")} minus chain_v1 (paired TM difference [95 % CI]): ' + '; '.join(wins) + '. The DC-colour control ctl_dc_lr (3 numbers, LR) is nearly as robust (ties by CI).'
    axb.axhline(0.9, color='#888', lw=0.8, ls='--')
    axb.text(7.05, 0.905, 'target 0.90', fontsize=7.5, color='#666', ha='right', va='bottom')
    axb.set_ylim(0.3, 1.03)
    axb.set_ylabel('Accuracy on the windows the model answers')
    axb.set_title('(b) Answered accuracy (own abstention)', loc='left', fontsize=10.5)
    axb.text(0.5, 0.04, 'chain_v1 keeps answering at about chance under stress;\nOxySeq\'s abstain head does not notice the low light', transform=axb.transAxes, ha='center', fontsize=8, color='#555')
    axc.set_ylim(-0.03, 1.03)
    axc.set_ylabel('Coverage (share of windows answered)')
    axc.set_title('(c) Coverage', loc='left', fontsize=10.5)
    axc.text(0.5, 0.04, 'PhotonDistill (v1, v2) answers fewer windows as the light weakens', transform=axc.transAxes, ha='center', fontsize=8, color='#555')
    fig.suptitle('Simulated distant-flash stress: only the held-out person is degraded (whole recording scaled), models not refit per level; diamond = out-of-family X1',
                 x=0.01, ha='left', fontsize=12, fontweight='bold')
    fig.text(0.01, -0.005, wins_txt, fontsize=9, color='#222')
    fig.text(0.01, -0.04, NOTE + ' Baseline-relative inputs cancel a constant attenuation by design. PhotonNet and OxySSL fail their null controls. Round-3 models: Amendment 8.', fontsize=8, color='#555')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, 'photon_stress_curve.png')


def arch_distill():
    t, _ = load()
    w = json.load(open(os.path.join(RES, 'distill_weights.json')))
    st = w['students']
    n_in, n_h1, n_h2, n_out = len(st[0]['w1'][0]), len(st[0]['w1']), len(st[0]['w2']), len(st[0]['wo'])
    n_par = sum(len(st[0][k]) * (len(st[0][k][0]) if isinstance(st[0][k][0], list) else 1) for k in ('w1', 'b1', 'w2', 'b2', 'wo', 'bo'))
    l0 = _row(t, 'distill', '0')
    res = []
    for lv in ('4', '5', 'X1'):
        r = _row(t, 'distill', lv)
        if r is not None:
            res.append(f'{"L" + lv if lv != "X1" else "X1"} {r["diff_vs_chain_v1"]:+.3f}')
    d = Diagram('PhotonDistill (shipped): one small trained network, taught by two simple teachers',
                f'Inference runs the student alone ({len(st)} seeds, {n_par:,} parameters each, ensemble mean). Teachers exist only at training time, refit inside every fold on the five training people.',
                figsize=(13.5, 7.4))
    yI, hI = 0.60, 0.25
    d.tag(0.0, yI + hI + 0.02, 'Inference (per 10 s window, 2 s hop)', GREY, fs=10)
    d.box('rgb', 0.00, yI, 0.14, hI, 'Phone camera\nper-frame ROI mean\nR, G, B\n(30 Hz, flash on)', CREAM, ORANGE, fs=8.6)
    d.box('feat', 0.17, yI, 0.19, hI, f'{n_in} causal window features\nrelative to the person\'s own\nlabel-free first minute:\n19 chain deltas (HR, RoR,\npulse shape), 15 signal-\nquality, 5 respiratory', CREAM, ORANGE, fs=8.0)
    d.box('prep', 0.39, yI, 0.10, hI, 'impute,\nclip,\nstandardise\n(training\nstatistics)', '#F2F2F2', GREY, fs=8.0)
    d.box('net', 0.52, yI, 0.17, hI, f'Student MLP\n{n_in} -> {n_h1} ReLU\n-> {n_h2} ReLU\n-> {n_out} heads', '#EEF4FA', BLUE, fs=9.4, bold=True)
    d.box('heads', 0.72, yI, 0.28, hI, 'Heads (one network, trained jointly)\nP(SpO2 < 90)  (hypoxia logit)\nSpO2 estimate\nabstain logit = P(hypoxia head is right);\nanswer if sigmoid >= tau (nested)', '#EEF4FA', BLUE, fs=8.3)
    for a, b in (('rgb', 'feat'), ('feat', 'prep'), ('prep', 'net'), ('net', 'heads')):
        d.arrow(a, 'r', b, 'l')
    yT, hT = 0.17, 0.27
    d.tag(0.0, yT + hT + 0.02, 'Training only (inside each outer fold: five training people; the held-out person is never seen)', GREY, fs=10)
    d.box('clean', 0.00, yT, 0.14, hT, 'Clean training\nrecordings', CREAM, ORANGE, fs=8.8)
    d.box('aug', 0.17, yT, 0.19, hT, 'Physics-sampled\ndistant-flash copies\n(FlashGap prior: d_rho,\nleak, noise, AE gain;\nown RNG, disjoint from\nthe stress levels and X1)', LAV, PURPLE, fs=7.9)
    d.box('tch', 0.39, yT, 0.22, hT, 'Teachers (fold-internal)\nlogistic chain v1\n-> soft targets, clean rows\nDC-colour LR (3 baseline-\nrelative ln DC values)\n-> soft targets, degraded rows', ROSE, VERM, fs=7.9, bold=False)
    d.box('loss', 0.64, yT, 0.36, hT, 'Loss per batch (normalised by composite class/row weights):\nclass-wtd BCE(label) + lam_kd T^2 class-wtd\nBCE(student/T, teacher/T) + 0.3 row-wtd Huber(SpO2)\n+ 0.5 row-wtd BCE(abstain, detached correctness);\nclean weight 1, degraded 0.25; pure KD omits label term', ROSE, VERM, fs=7.9)
    d.arrow('clean', 'r', 'aug', 'l')
    d.arrow('aug', 'r', 'tch', 'l')
    d.arrow('tch', 'r', 'loss', 'l')
    d.tag(0.605, yT + hT / 2 + 0.025, 'soft\ntargets', '#444', fs=7.6)
    lx = d.side('loss', 't')[0] - 0.08
    nx = d.side('net', 'b')[0]
    d.elbow([(lx, yT + hT), (lx, 0.515), (nx, 0.515), (nx, yI - 0.003)], VERM, ls='--', label='gradients (training only)', lpos=((lx + nx) / 2, 0.52), fs=8)
    l0txt = (f'Clean L0 TM {l0["tm_bacc"]:.3f} vs chain_v1, paired {l0["diff_vs_chain_v1"]:+.3f} [{l0["diff_lo"]:+.3f}, {l0["diff_hi"]:+.3f}] (a loss). '
             if l0 is not None else '')
    d.tag(0.0, 0.045, l0txt + 'Simulated distant flash: ' + ', '.join(res) + ' (paired, vs chain_v1).', GREY, fs=8.5)
    d.done('photon_architecture.png')



def arch_distill2():
    """PhotonDistill v2 (round 3, shipped after the 20:22 CT lock). Layer sizes are read per seed from results/photon/distill2_weights.json."""
    t, _ = load()
    w = json.load(open(os.path.join(RES, 'distill2_weights.json')))
    st = w['students']
    n_in, n_out = len(st[0]['w1'][0]), len(st[0]['wo'])
    hs = [(len(x['w1']), len(x['w2'])) for x in st]
    npar = [sum(len(x[k]) * (len(x[k][0]) if isinstance(x[k][0], list) else 1) for k in ('w1', 'b1', 'w2', 'b2', 'wo', 'bo')) for x in st]
    widths = ' / '.join(str(h1) for h1, _ in hs)
    l0 = _row(t, 'distill2', '0')
    res = []
    for lv in ('3', '4', '5', 'X1'):
        r = _row(t, 'distill2', lv)
        if r is not None:
            res.append(f'{"L" + lv if lv != "X1" else "X1"} {r["diff_vs_chain_v1"]:+.3f} [{r["diff_lo"]:+.3f}, {r["diff_hi"]:+.3f}]')
    d = Diagram('PhotonDistill2: distilled student ensemble trained from two fold-internal teachers',
                f'Inference runs only the students: {len(st)} seeds, widths {widths}, {" / ".join(f"{n:,}" for n in npar)} parameters, ensemble mean, answer if abstain >= tau {w["tau"]:.3f}. '
                'Teachers are training-only.',
                figsize=(13.5, 7.4))
    yI, hI = 0.60, 0.25
    d.tag(0.0, yI + hI + 0.02, 'Inference (per 10 s window, 2 s hop; same front end as PhotonDistill)', GREY, fs=10)
    d.box('rgb', 0.00, yI, 0.14, hI, 'Phone camera\nper-frame ROI mean\nR, G, B\n(30 Hz, flash on)', CREAM, ORANGE, fs=8.6)
    d.box('feat', 0.17, yI, 0.19, hI, f'{n_in} causal window features\nrelative to the person\'s own\nlabel-free first minute:\n19 chain deltas (HR, RoR,\npulse shape), 15 signal-\nquality, 5 respiratory', CREAM, ORANGE, fs=8.0)
    d.box('prep', 0.39, yI, 0.10, hI, 'impute,\nclip,\nstandardise\n(training\nstatistics)', '#F2F2F2', GREY, fs=8.0)
    d.box('net', 0.52, yI, 0.17, hI, f'Student MLP (x{len(st)} seeds)\n{n_in} -> H ReLU -> H ReLU\n-> {n_out} heads\nH = {widths}', '#EEF4FA', BLUE, fs=9.0, bold=True)
    d.box('heads', 0.72, yI, 0.28, hI, 'Heads (one network, trained jointly)\nP(SpO2 < 90)  (hypoxia logit)\nSpO2 estimate\nabstain logit = P(hypoxia head is right);\nanswer if sigmoid >= tau (nested)', '#EEF4FA', BLUE, fs=8.3)
    for a, b in (('rgb', 'feat'), ('feat', 'prep'), ('prep', 'net'), ('net', 'heads')):
        d.arrow(a, 'r', b, 'l')
    yT, hT = 0.17, 0.27
    d.tag(0.0, yT + hT + 0.02, 'Training only (inside each outer fold: five training people; the held-out person is never seen)', GREY, fs=10)
    d.box('clean', 0.00, yT, 0.14, hT, 'Clean training\nrecordings', CREAM, ORANGE, fs=8.8)
    d.box('aug', 0.17, yT, 0.19, hT, 'Physics-sampled\ndistant-flash copies\n(FlashGap prior: d_rho,\nleak, noise, AE gain;\nown RNG, disjoint from\nthe stress levels and X1)', LAV, PURPLE, fs=7.9)
    d.box('tch', 0.39, yT, 0.21, hT, 'Teachers (fold-internal)\nlogistic chain v1 -> clean rows\nDC-colour LR -> degraded rows\n(a GBDT-augmented teacher was\noffered, never chosen: 0/18 folds;\nno physics teacher)', ROSE, VERM, fs=7.7, bold=False)
    d.box('loss', 0.655, yT, 0.345, hT, 'Loss per batch (normalised by composite class/row weights):\nclass-wtd BCE(label) + lam_kd T^2 class-wtd\nBCE(student/T, teacher/T) + 0.3 row-wtd Huber(SpO2)\n+ 0.5 row-wtd BCE(abstain, detached correctness);\npure KD omits label term. Nested grid: teacher x\nlam_kd x T, then width H x weight decay; tau nested', ROSE, VERM, fs=7.7)
    d.arrow('clean', 'r', 'aug', 'l')
    d.arrow('aug', 'r', 'tch', 'l')
    d.arrow('tch', 'r', 'loss', 'l')
    d.tag(0.609, yT + hT / 2 + 0.045, 'soft\ntargets', '#444', fs=7.2)
    lx = d.side('loss', 't')[0] - 0.08
    nx = d.side('net', 'b')[0]
    d.elbow([(lx, yT + hT), (lx, 0.515), (nx, 0.515), (nx, yI - 0.003)], VERM, ls='--', label='gradients (training only)', lpos=((lx + nx) / 2, 0.52), fs=8)
    l0txt = (f'Clean L0 TM {l0["tm_bacc"]:.3f} [{l0["tm_lo"]:.3f}, {l0["tm_hi"]:.3f}]; vs chain_v1 paired {l0["diff_vs_chain_v1"]:+.3f} [{l0["diff_lo"]:+.3f}, {l0["diff_hi"]:+.3f}] '
             f'({l0["verdict"]}, {int(l0["n_people_improved"])}/{int(l0["n_people_compared"])} people better). ' if l0 is not None else '')
    d.tag(0.0, 0.075, l0txt, GREY, fs=8.5)
    d.tag(0.0, 0.035, 'Simulated distant flash, paired vs chain_v1: ' + '; '.join(res) + '.', GREY, fs=8.5)
    d.done('photon_architecture.png')


ARCH = {'distill2': arch_distill2, 'distill': arch_distill, 'twin_gate': arch_twin_gate, 'twin_inverse': arch_twin_inverse, 'flashgap': arch_flashgap, 'oxytrack': arch_oxytrack}


# --------------------------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('figs', nargs='*', help='subset of: results stress architecture (default: all three)')
    ap.add_argument('--mark-winner', action='store_true', help='bold and label the --winner model in the results and stress figures (use only after the winner rule was applied)')
    ap.add_argument('--winner', choices=sorted(ARCH), default='distill2', help='model whose architecture is drawn and, with --mark-winner, highlighted (default distill2, the shipped round-3 model; distill and distill2 use the grouped layout)')
    ap.add_argument('--all-variants', action='store_true', help='forest plot and stress curves also for every ablation, seed file and control')
    a = ap.parse_args(argv)
    todo = a.figs or ['results', 'stress', 'architecture']
    bad = [f for f in todo if f not in ('results', 'stress', 'architecture')]
    if bad:
        ap.error(f'unknown figure(s): {bad}')
    mark = a.winner if a.mark_winner else None
    r2 = a.winner in SHIPPED_LAYOUT and not a.all_variants         # grouped round-2/3 layout
    if 'results' in todo:
        fig_results_r2(a.winner) if r2 else fig_results(mark, a.all_variants)
    if 'stress' in todo:
        fig_stress_r2(a.winner) if r2 else fig_stress(mark, a.all_variants)
    if 'architecture' in todo:
        ARCH[a.winner]()


if __name__ == '__main__':
    main()
