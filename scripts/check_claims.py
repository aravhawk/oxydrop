"""Check that README.md and MODEL.md quote only numbers that come from results/ml/*.csv and results/photon/*.csv.

    python scripts/check_claims.py            # exit 1 on any failure

Checks
  1. the committed documents equal a fresh render of docs/templates/*.md.in (so every number was produced by scripts/ml_numbers.py);
  2. an INDEPENDENT recomputation of the headline numbers straight from the CSV files (own pandas code, not the template resolver) appears in
     README.md and MODEL.md where it is quoted;
  3. templates contain no hand-typed result numbers: every decimal outside a {{token}}, a code span or a URL must be on a short allowlist of
     literature values and design constants;
  4. every 3-decimal number in the rendered documents is found in some results/ml or results/photon file (or is a documented difference);
  5. no em dashes; paper/OxyDrop_paper.pdf exists and contains the headline number.
"""
from __future__ import annotations

import glob
import itertools
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_docs  # noqa: E402
import ml_numbers as N  # noqa: E402

ROOT = N.ROOT
RES = N.RES
PHOTON = N.PHOTON
DOCS = ['README.md', 'MODEL.md']
fails: list[str] = []
warns: list[str] = []


def fail(msg):
    fails.append(msg)
    print('FAIL', msg)


def read(p):
    return open(os.path.join(ROOT, p), encoding='utf-8').read()


def f3(x):
    return f'{float(x):.3f}'


def csv(name):
    return pd.read_csv(os.path.join(RES, name))


# ----------------------------------------------------------------------------------------------------------------------- 1. fresh render
def check_render():
    out, _ = render_docs.render_all()
    for dst, txt in out.items():
        if read(dst) != txt:
            fail(f'{dst} differs from a fresh render: run `python scripts/render_docs.py`')
    return out


# ----------------------------------------------------------------------------------------------------------------------- 2. independent recomputation
def independent_claims() -> list[tuple[str, str, list[str]]]:
    """(label, expected string, documents that must contain it)"""
    alltwo = ['README.md', 'MODEL.md']
    md = ['MODEL.md']
    claims = []
    b = csv('baselines_P1.csv')
    r = b[(b.model == 'chain_v1') & (b.variant == 'full') & (b.metric == 'tm_bacc')].iloc[0]
    claims.append(('P1 best baseline chain_v1 TM bacc', f'{f3(r.pooled)} [{f3(r.pooled_lo)}, {f3(r.pooled_hi)}]', alltwo))
    r = b[(b.model == 'clock') & (b.variant == 'full') & (b.metric == 'tm_bacc')].iloc[0]
    claims.append(('P1 clock TM bacc', f3(r.pooled), md))
    r = b[(b.model == 'chain_v2') & (b.variant == 'full') & (b.metric == 'tm_bacc')].iloc[0]
    claims.append(('P1 chain_v2 TM bacc', f3(r.pooled), md))
    h = csv('hybrid_p1_final.csv').set_index('model')
    r = h.loc['HYBRID_FINAL']
    claims.append(('P1 hybrid', f'{f3(r.tm_bacc)} [{f3(r.ci_lo)}, {f3(r.ci_hi)}]', alltwo))
    claims.append(('P1 chain same levers', f3(h.loc['CHAIN_SAME_LEVERS'].tm_bacc), alltwo))
    claims.append(('P1 default_R', f3(h.loc['default_R'].tm_bacc), md))
    p = csv('hybrid_p1_final_paired.csv')
    r = p[(p.model == 'HYBRID_FINAL') & (p.baseline == 'chain_v1')].iloc[0]
    claims.append(('P1 hybrid minus chain_v1', f'{r["diff"]:+.3f} [{f3(r.lo)}, {f3(r.hi)}]', alltwo))
    a = csv('ablation_core.csv')
    r = a[(a.variant == 'full') & (a.p23_kind == 'p23')].iloc[0]
    claims.append(('P1 CNN full (3-seed mean) with CI', f'{f3(r.p1_tm_bacc)}', alltwo))
    claims.append(('P1 CNN full CI', f'[{f3(r.p1_tm_bacc_lo)}, {f3(r.p1_tm_bacc_hi)}]', alltwo))
    claims.append(('P3 CNN MAE', f3(r.p3_mae), md))
    r2 = a[(a.variant == 'no_openox') & (a.p23_kind == 'p23k')].iloc[0]
    claims.append(('P1 without OpenOx', f3(r2.p1_tm_bacc), alltwo))
    c = csv('cnn_vs_baselines_paired.csv')
    r = c[(c.task == 'P1') & (c.seed == -1) & (c.baseline == 'chain_v1')].iloc[0]
    claims.append(('P1 CNN 3-seed ensemble', f3(r.cnn), alltwo))
    claims.append(('P1 CNN ensemble minus chain', f'{r["diff"]:+.3f} [{f3(r.lo)}, {f3(r.hi)}]', md))
    for s in (0, 1, 2):
        rr = c[(c.task == 'P1') & (c.seed == s) & (c.baseline == 'chain_v1')].iloc[0]
        claims.append((f'P1 CNN seed {s}', f3(rr.cnn), md))
    h2 = csv('hybrid_p2.csv')
    r = h2[(h2.scope == 'all') & (h2.model == 'HYBRID_agree')].iloc[0]
    claims.append(('P2 hybrid within 5', f'{f3(r.within5_full)} [{f3(r.lo)}, {f3(r.hi)}]', md))
    b2 = csv('baselines_P2.csv')
    r = h2[(h2.scope == 'all') & (h2.model == 'v2_spectral_acf__forced')].iloc[0]
    claims.append(('P2 best baseline v2 spectral', f'{f3(r.within5_full)} [{f3(r.lo)}, {f3(r.hi)}]', md))
    hp = csv('hybrid_p2_paired.csv')
    r = hp[(hp.scope == 'all') & (hp.model == 'HYBRID_agree') & (hp.baseline == 'v2_spectral_acf__forced')].iloc[0]
    claims.append(('P2 paired difference', f'{r["diff"]:+.3f} [{f3(r.lo)}, {f3(r.hi)}]', md))
    b3 = csv('baselines_P3.csv')
    r = b3[(b3.model == 'train_mean') & (b3.metric == 'mae')].iloc[0]
    claims.append(('P3 train-mean MAE', f3(r.pooled), md))
    g = csv('hybrid_p1_final_gap.csv').set_index('model')
    claims.append(('hybrid pooled gap', f'{g.loc["HYBRID_FINAL"].gap_pooled:+.3f}', md))
    claims.append(('chain same levers pooled gap', f'{g.loc["CHAIN_SAME_LEVERS"].gap_pooled:+.3f}', md))
    b1 = b[(b.model == 'chain_v1') & (b.variant == 'full') & (b.metric == 'tm_bacc')].iloc[0]
    claims.append(('v1 chain gap on pooled people', f'{b1.train_mean - b1.pooled:+.3f}', md))
    sh = b[(b.model == 'chain_v1') & (b.variant == 'band_shipped')]
    cov = sh[sh.metric == 'coverage'].iloc[0].pooled
    acc = sh[sh.metric == 'acc'].iloc[0].pooled
    claims.append(('v1 shipped band coverage', f'{100 * cov:.1f}%', md))
    claims.append(('v1 shipped band accuracy', f'{100 * acc:.1f}%', md))
    # ---- conformal, OpenOximetry and HR voting (independent code, straight from the CSVs)
    cc = csv('conformal_curve.csv')
    for sysname in ('deployed_R', 'final', 'chain_v1'):
        r = cc[(cc.system == sysname) & (cc.method == 'mondrian') & ((cc.param - 0.10).abs() < 1e-9)].iloc[0]
        claims.append((f'conformal alpha 0.10 coverage ({sysname})', f'{100 * r.coverage:.1f}%', md))
        claims.append((f'conformal alpha 0.10 accuracy on answered ({sysname})', f'{100 * r.acc:.1f}%', md))
        claims.append((f'conformal alpha 0.10 hypoxic alerted ({sysname})', f'{100 * r.alert_share_all:.1f}%', md))
        claims.append((f'conformal alpha 0.10 coverage with interval ({sysname})', f'{100 * r.coverage:.1f}% [{100 * r.coverage_lo:.1f}%, {100 * r.coverage_hi:.1f}%]', md))
        claims.append((f'conformal alpha 0.10 accuracy with interval ({sysname})', f'{100 * r.acc:.1f}% [{100 * r.acc_lo:.1f}%, {100 * r.acc_hi:.1f}%]', md))
        claims.append((f'conformal alpha 0.10 hypoxic called Normal ({sysname})', f'{100 * r.confident_miss:.1f}%', md))
    cm = csv('conformal_matched.csv')
    for sysname in ('deployed_R', 'chain_v1', 'final'):
        for ref in ('v1', 'v2'):
            r = cm[(cm.system == sysname) & (cm.reference == ref) & (cm.variant == 'conformal_mondrian')].iloc[0]
            if sysname != 'final' or ref == 'v1':
                claims.append((f'matched coverage {ref} {sysname} accuracy', f'{100 * r.acc:.1f}%', md))
            claims.append((f'matched coverage {ref} {sysname} difference', f'{100 * r.diff_acc:+.1f} [{100 * r.diff_lo:+.1f}, {100 * r.diff_hi:+.1f}]', md))
    pp = csv('conformal_per_person.csv')
    r = pp[(pp.system == 'deployed_R') & (pp.method == 'mondrian') & ((pp.alpha - 0.1).abs() < 1e-9) & (pp.person == 'hof_100001')].iloc[0]
    claims.append(('person 1 hypoxic called Normal (deployed R)', f'{100 * r.confident_miss:.1f}%', md))
    # pipeline R and the weak-pulse guard
    claims.append(('P1 deployed R with interval', f'{f3(h.loc["default_R"].tm_bacc)} [{f3(h.loc["default_R"].ci_lo)}, {f3(h.loc["default_R"].ci_hi)}]', md))
    ood = csv('ood_ac_range.csv')
    for ds in ('mths', 'butppg'):
        claims.append((f'guard refusal share {ds}', f'{100 * ood[(ood.dataset == ds) & (ood.percentile == 0.1)].iloc[0].share_below_cut:.1f}%', md))
    hp_ = csv('hybrid_p2_paired.csv')
    r = hp_[(hp_.scope == 'butppg') & (hp_.model == 'HYBRID_agree') & (hp_.baseline == 'v2_spectral_acf__forced')].iloc[0]
    claims.append(('P2 paired difference BUT PPG', f'{r["diff"]:+.3f} [{f3(r.lo)}, {f3(r.hi)}]', md))
    rules = csv('hybrid_p2_rules.csv').set_index('rule')
    claims.append(('P2 Hoffman spectral within 5', f3(rules.loc['spec'].within5_full), md))
    claims.append(('P2 Hoffman agree within 5', f3(rules.loc['agree'].within5_full), md))
    ov = csv('openox_spo2_overall.csv')
    for mdl in ('R', 'ror_textbook'):
        r = ov[(ov.label == 'lag_star') & (ov.model == mdl)].iloc[0]
        claims.append((f'OpenOx SaO2 MAE {mdl}', f'{r.mae:.2f} [{r.mae_lo:.2f}, {r.mae_hi:.2f}]', md))
    r = ov[(ov.label == 'lag_star') & (ov.model == 'train_mean')].iloc[0]
    claims.append(('OpenOx SaO2 MAE train mean', f'{r.mae:.2f}', md))
    pr = csv('openox_spo2_paired.csv')
    r = pr[(pr.label == 'lag_star') & (pr.model == 'R') & (pr.baseline == 'ror_textbook')].iloc[0]
    claims.append(('OpenOx CNN minus textbook', f'{r.diff_model_minus_baseline:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]', md))
    gp = csv('openox_spo2_gaps.csv')
    r = gp[(gp.label == 'lag_star') & (gp.scheme == 'ita') & (gp.model == 'R') & (gp.metric == 'mae')].iloc[0]
    claims.append(('OpenOx ITA MAE gap', f'{r.gap:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]', md))
    cb = csv('openox_spo2_contact_bias_gaps.csv').set_index('scheme')
    claims.append(('contact bias gap Monk', f'{cb.loc["monk"].gap:+.2f} [{cb.loc["monk"].lo:+.2f}, {cb.loc["monk"].hi:+.2f}]', md))
    claims.append(('contact bias gap ITA', f'{cb.loc["ita"].gap:+.2f} [{cb.loc["ita"].lo:+.2f}, {cb.loc["ita"].hi:+.2f}]', md))
    lg = csv('openox_spo2_lag.csv')
    r = lg[(lg.kind == 'estimate') & (lg.method == 'ppg')].iloc[0]
    claims.append(('OpenOx lag', f'[{int(r.ci_lo)}, {int(r.ci_hi)}]', md))
    hv = csv('hr_vote_summary.csv')
    rule = 'vote+harmonic+octave+median5'
    for ds in ('butppg', 'mths'):
        r = hv[(hv.dataset == ds) & (hv.variant == rule) & (hv.scope == 'clean')].iloc[0]
        claims.append((f'HR vote clean MAE {ds}', f'{r.mae:.2f}', md))
    sb = csv('hr_vote_slow_band.csv').set_index('estimator')
    claims.append(('slow pulse MAE floor 51', f'{sb.loc["spec_band51"].mae:.1f}', md))
    claims.append(('slow pulse MAE floor 40', f'{sb.loc["spec_band40"].mae:.1f}', md))
    ssl = json.load(open(os.path.join(RES, 'ssl_manifest.json')))
    claims.append(('SSL rows', f"{ssl['ssl_full']['rows']:,}", md))
    try:
        sys.path.insert(0, os.path.join(ROOT, 'python'))
        from oxydrop_ml.model import OxyNet, student_cfg  # type: ignore
        n = sum(p_.numel() for k, p_ in OxyNet(student_cfg()).named_parameters() if not k.startswith('aux_spo2'))
        claims.append(('parameter count from the model code', f'{n:,}', alltwo))
    except Exception as e:  # torch missing: skip, not a failure
        warns.append(f'parameter count not re-derived ({type(e).__name__})')
    # ---- photon harness: round-3 primary model PhotonDistill2 (distill2) and the round-2 model it replaced, straight from results/photon with own code
    t = pd.read_csv(os.path.join(PHOTON, 'TABLE.csv'), dtype={'level': str}).set_index(['model', 'level'])
    sd = lambda x: f'{x:+.3f}'
    q0, c0, qx, cx, d0 = t.loc[('distill2', '0')], t.loc[('chain_v1', '0')], t.loc[('distill2', 'X1')], t.loc[('chain_v1', 'X1')], t.loc[('distill', '0')]
    paired = lambda r: f'{sd(r.diff_vs_chain_v1)} [{f3(r.diff_lo)}, {f3(r.diff_hi)}]'
    claims.append(('photon: PhotonDistill2 L0 TM [CI]', f'{f3(q0.tm_bacc)} [{f3(q0.tm_lo)}, {f3(q0.tm_hi)}]', alltwo))
    claims.append(('photon: PhotonDistill2 L0 paired diff vs chain_v1', paired(q0), alltwo))
    claims.append(('photon: PhotonDistill2 L0 people better', f'{int(q0.n_people_improved)}/{int(q0.n_people_compared)}', alltwo))
    ver = 'is on par with' if q0.diff_lo <= 0 <= q0.diff_hi else ('loses to' if q0.diff_hi < 0 else 'beats')
    claims.append(('photon: PhotonDistill2 verdict at L0 (from the CI)', f'{ver} the logistic chain on clean light', md))
    # The pre-correction GPU rerun is outside the current evidence chain. If regenerated in future, keep its table and compare file consistent.
    if ('distill2_gpu', '0') in t.index and ('distill2_gpu', 'X1') in t.index:
        g0, gx = t.loc[('distill2_gpu', '0')], t.loc[('distill2_gpu', 'X1')]
        gcmp = pd.read_csv(os.path.join(PHOTON, 'distill2_gpu_compare.csv')).set_index(['model', 'level'])
        if abs(float(gcmp.loc[('distill2_gpu', 'L0')].tm) - g0.tm_bacc) > 6e-4 or abs(float(gcmp.loc[('distill2_gpu', 'L0')].d_chain_v1) - g0.diff_vs_chain_v1) > 6e-4:
            fail('distill2_gpu_compare.csv and TABLE.csv disagree on the GPU rerun at L0')
        claims.append(('photon: PhotonDistill2 GPU rerun L0 TM [CI]', f'{f3(g0.tm_bacc)} [{f3(g0.tm_lo)}, {f3(g0.tm_hi)}]', alltwo))
        claims.append(('photon: PhotonDistill2 GPU rerun L0 paired diff vs chain_v1', paired(g0), alltwo))
        claims.append(('photon: PhotonDistill2 GPU rerun X1', f3(gx.tm_bacc), alltwo))
    claims.append(('photon: chain_v1 L0 on the photon harness', f'{f3(c0.tm_bacc)} [{f3(c0.tm_lo)}, {f3(c0.tm_hi)}]', alltwo))
    claims.append(('photon: X1 distill2 TM', f3(qx.tm_bacc), alltwo))
    claims.append(('photon: X1 chain_v1 TM', f3(cx.tm_bacc), alltwo))
    claims.append(('photon: round-2 PhotonDistill L0 (replaced)', f'{f3(d0.tm_bacc)} [{f3(d0.tm_lo)}, {f3(d0.tm_hi)}]', md))
    claims.append(('photon: round-2 PhotonDistill paired diff vs chain_v1', paired(d0), md))
    for lv in ('3', '4', '5', 'X1'):
        r = t.loc[('distill2', lv)]
        claims.append((f'photon: PhotonDistill2 {lv} paired diff', paired(r), md))
    cmp_ = pd.read_csv(os.path.join(PHOTON, 'distill2_compare.csv')).set_index(['model', 'level'])
    r = cmp_.loc[('distill2', 'L0')]
    claims.append(('photon: PhotonDistill2 minus PhotonDistill at L0', f'{sd(r.d_distill)} [{f3(r.d_distill_lo)}, {f3(r.d_distill_hi)}]', md))
    w3 = pd.read_csv(os.path.join(PHOTON, 'WINNER3.csv')).set_index('model')
    stress_mean = np.mean([float(t.loc[('distill2', lv)].diff_vs_chain_v1) for lv in ('3', '4', '5', 'X1')])
    claims.append(('photon: round-3 stress mean vs chain (g3)', sd(stress_mean), md))
    claims.append(('photon: WINNER3 winner is distill2', 'distill2', []))
    if int(w3.loc['distill2'].winner) != 1:
        fail('results/photon/WINNER3.csv does not mark distill2 as the winner (historical selection artifact)')
    nl = [float(t.loc[(m, '0')].tm_bacc) for m in ('distill2_null', 'distill2_d1_null', 'distill2_d2_null')]
    claims.append(('photon: PhotonDistill2 null mean (3 draws)', f3(np.mean(nl)), md))
    wq = json.load(open(os.path.join(PHOTON, 'distill2_weights.json')))
    width_vals = [len(x['w1']) for x in wq['students']]
    param_vals = [sum(len(x[k]) * (len(x[k][0]) if isinstance(x[k][0], list) else 1) for k in ('w1', 'b1', 'w2', 'b2', 'wo', 'bo')) for x in wq['students']]
    widths = str(width_vals[0]) if len(set(width_vals)) == 1 else ' / '.join(str(x) for x in width_vals)
    npar = f'{param_vals[0]:,}' if len(set(param_vals)) == 1 else ' / '.join(f'{x:,}' for x in param_vals)
    claims.append(('photon: PhotonDistill2 widths from the weights file', widths, alltwo))
    claims.append(('photon: PhotonDistill2 parameters from the weights file', npar, alltwo))
    fi = json.load(open(os.path.join(PHOTON, 'distill2_fold_info.json')))
    folds = [x for k in ('distill2_s0', 'distill2_s1', 'distill2_s2') for x in fi[k]]
    nbase = sum(1 for x in folds if x['teacher'] == 'base')
    if nbase != len(folds):
        fail(f'distill2_fold_info.json: the GBDT teacher was chosen in {len(folds) - nbase} folds, but the documents say it was never chosen')
    return claims


def check_independent(rendered: dict):
    for label, expect, docs in independent_claims():
        for d in docs:
            if d not in rendered:
                continue
            if expect not in rendered[d]:
                fail(f'{d}: expected "{expect}" ({label}) not found')



# ----------------------------------------------------------------------------------------------------------------------- 2b. exported conformal metadata
def check_model_metadata():
    """Verify models/conformal.json nested_evaluation matches results/ml/conformal_curve.csv."""
    cc = csv('conformal_curve.csv')
    cf = lambda sysname: cc[(cc.system == sysname) & (cc.method == 'mondrian') & ((cc.param - 0.10).abs() < 1e-9)].iloc[0]
    d, c, fnl = cf('deployed_R'), cf('chain_v1'), cf('final')
    meta = json.load(open(os.path.join(ROOT, 'models/conformal.json'))).get('nested_evaluation') or {}
    for key, row in (('deployed_pipeline_R', d), ('chain_only_control', c), ('per_person_selected_hybrid', fnl)):
        m = meta.get(key, {})
        if abs(m.get('coverage', -1) - row.coverage) > 5e-5 or abs(m.get('accuracy_on_answered', -1) - row.acc) > 5e-5 or abs(m.get('share_of_hypoxic_windows_alerted', -1) - row.alert_share_all) > 5e-5:
            fail(f'models/conformal.json nested_evaluation.{key} differs from results/ml/conformal_curve.csv (rebuild with `python -m oxydrop_ml.export_conformal build`)')

# ----------------------------------------------------------------------------------------------------------------------- 3. hand-typed numbers in templates
ALLOW_DECIMALS = {
    '5.00',          # Hoffman 2022 SpO2 MAE (literature)
    '0.5', '0.50', '0.7',    # design constants: fixed decision threshold, chance baseline, band-pass lower edge
    '0.2', '1.1', '1.0', '2.0', '1.5', '0.9', '0.8', '1.4', '3.12',  # version strings, feature timing constants, band names
    '4.0',           # CC BY 4.0 / CC BY-NC-ND 4.0 licence versions
    '0.10',          # declared conformal miscoverage level alpha (Amendment 5, before any result)
    '11.6',          # million multiply-adds per window (python/oxydrop_ml/MODEL_SPEC.md, measured by model.py)
    '0.55',          # null-control ceiling of the round-2 rule (Amendment 7 rule 5, stated before any round-2 score)
    '0.02',          # g2 margin of the round-3 replacement rule (Amendment 8)
}
TOKEN = re.compile(r'\{\{[^{}]+\}\}')
CODE = re.compile(r'```.*?```|`[^`\n]+`', re.S)
URL = re.compile(r'https?://\S+|\]\([^)]*\)|<!--.*?-->', re.S)


def check_templates():
    for tpl in glob.glob(os.path.join(ROOT, 'docs', 'templates', '*.md.in')):
        txt = open(tpl, encoding='utf-8').read()
        txt = TOKEN.sub(' ', URL.sub(' ', CODE.sub(' ', txt)))
        txt = re.sub(r'\bv\d+(\.\d+)*\b|\bdoi:\S+|\b\d+\.\d+\.\d+\b|arXiv:\S+', ' ', txt)       # version strings, dois, arXiv ids
        txt = re.sub(r'^#+ .*$', ' ', txt, flags=re.M)                                           # headings (section numbers)
        for m in re.finditer(r'(?<![\w.])(\d+\.\d+)(?![\w])', txt):
            if m.group(1) not in ALLOW_DECIMALS:
                line = txt[:m.start()].count('\n') + 1
                fail(f'{os.path.basename(tpl)} line ~{line}: hand-typed decimal {m.group(1)!r} (use a {{{{token}}}} or add it to ALLOW_DECIMALS with a reason)')
        for m in re.finditer(r'\b(\d{1,3}(?:\.\d+)?)\s?%', txt):
            if m.group(1) not in ('81', '79', '100', '95', '90', '10'):   # literature rates, 95% intervals, SpO2 < 90% definition, 10% = 1 - (1 - alpha) target
                line = txt[:m.start()].count('\n') + 1
                fail(f'{os.path.basename(tpl)} line ~{line}: hand-typed percentage {m.group(0)!r}')


# ----------------------------------------------------------------------------------------------------------------------- 4. traceability of every 3-decimal number
def value_set() -> set[str]:
    s: set[str] = set()
    for p in glob.glob(os.path.join(RES, '*.csv')) + glob.glob(os.path.join(PHOTON, '*.csv')):          # results/ml and the photon harness (TABLE, STRESS, NULLS)
        if p.endswith('CLAIMS_MANIFEST.csv'):
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        for col in df.select_dtypes(include=[np.number]).columns:
            v = df[col].dropna().to_numpy(dtype=float)
            for x in v:
                s.add(f'{x:.3f}')
                s.add(f'{abs(x):.3f}')
                s.add(f'{100 * x:.1f}')
    for p in glob.glob(os.path.join(RES, '*.json')) + [os.path.join(ROOT, 'models', 'hybrid_weights.json'), os.path.join(PHOTON, 'distill_weights.json'), os.path.join(PHOTON, 'distill2_weights.json')]:
        if not os.path.exists(p):
            continue
        def walk(o):
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, float):
                s.add(f'{o:.3f}')
                s.add(f'{o:.2f}')
        walk(json.load(open(p)))
    return s


def derived_set() -> set[str]:
    """Documented derived values: train-minus-held-out gaps and differences of two CSV values that the documents quote."""
    s: set[str] = set()
    for t in ('P1', 'P2', 'P3'):
        d = csv(f'baselines_{t}.csv')
        for _, r in d.iterrows():
            if pd.notna(r.train_mean) and pd.notna(r.pooled):
                s.add(f'{abs(r.train_mean - r.pooled):.3f}')
    a = csv('ablation_core.csv')
    full = a[(a.variant == 'full') & (a.p23_kind == 'p23')].iloc[0]
    full0 = a[(a.variant == 'full (seed 0)') & (a.p23_kind == 'p23k')].iloc[0]
    for _, r in a.iterrows():
        for col in ('p1_tm_bacc', 'p2_within5', 'p3_mae'):
            for ref in (full, full0):
                if pd.notna(r[col]) and pd.notna(ref[col]):
                    s.add(f'{abs(r[col] - ref[col]):.3f}')
    g = csv('hybrid_p1_final_gap.csv')
    for _, r in g.iterrows():
        for a_, b_ in (('train_pooled', 'heldout_pooled'), ('inner_cv_mean', 'heldout_pooled')):
            s.add(f'{abs(r[a_] - r[b_]):.3f}')
    h2 = csv('hybrid_p2.csv')
    r1 = h2[(h2.scope == 'all') & (h2.model == 'HYBRID_agree')].iloc[0]
    r2 = h2[(h2.scope == 'all') & (h2.model == 'cnn_alone')].iloc[0]
    s.add(f'{abs(r1.within5_full - r2.within5_full):.3f}')
    # photon harness: mean TM over the null draws of each round-2 model (ml_numbers.ph_null; the rule of Amendment 7 uses the mean)
    t = pd.read_csv(os.path.join(PHOTON, 'TABLE.csv'), dtype={'level': str})
    for m in set(t.model):
        for kind in ('null', 'blank'):
            d = N.ph_null(m, kind)
            if d:
                s.add(f'{np.mean([x for _, x in d]):.3f}')
    return s


def check_traceable(rendered: dict):
    vs = value_set() | derived_set()
    for d in ('README.md', 'MODEL.md'):
        txt = rendered[d]
        txt = CODE.sub(' ', URL.sub(' ', txt))
        missing = sorted({m.group(1) for m in re.finditer(r'(?<![\w.])[+-]?(\d+\.\d{3})(?![\w.])', txt) if m.group(1) not in vs and m.group(1) not in ('0.000',)})
        if missing:
            fail(f'{d}: 3-decimal numbers not found in any results/ml or results/photon file: {missing[:15]}')


# ----------------------------------------------------------------------------------------------------------------------- 5. style and PDF
def check_style():
    for d in DOCS + ['DATA_LICENSES.md']:
        t = read(d)
        if '\u2014' in t:
            fail(f'{d}: contains an em dash')
    for tpl in glob.glob(os.path.join(ROOT, 'docs', 'templates', '*.in')):
        if '\u2014' in open(tpl, encoding='utf-8').read():
            fail(f'{os.path.basename(tpl)}: contains an em dash')
    # no accuracy-target claims: SpO2 < 90% (the label threshold) is fine, a 90% target / goal for the model is not
    ninety = re.compile(r'90\s?(%|percent)\s+(target|goal)|(target|goal)\s+(of|was|is)\s+(a\s+)?90\s?(%|percent)|reach(ed)?\s+90\s?(%|percent)|90\s?(%|percent)\s+(accuracy|balanced)', re.I)
    for d in DOCS + glob.glob(os.path.join(ROOT, 'docs', 'templates', '*.in')):
        p = d if os.path.isabs(d) else os.path.join(ROOT, d)
        for i, line in enumerate(open(p, encoding='utf-8').read().splitlines(), 1):
            if ninety.search(line):
                fail(f'{os.path.relpath(p, ROOT)}:{i}: 90% target wording')


def check_pdf():
    pdf = os.path.join(ROOT, 'paper', 'OxyDrop_paper.pdf')
    if not os.path.exists(pdf):
        fail('paper/OxyDrop_paper.pdf missing (cd paper && latexmk -pdf OxyDrop_paper.tex)')
        return
    missing = [tool for tool in ('pdfinfo', 'pdftotext') if not shutil.which(tool)]
    if missing:
        warns.append('PDF checks incomplete: missing ' + ', '.join(missing) + ' (install poppler-utils)')
        if 'pdfinfo' in missing:
            warns.append('pdfinfo not found: PDF page count not checked')
        if 'pdftotext' in missing:
            warns.append('pdftotext not found: PDF staleness/content checks not run')
        print('paper/OxyDrop_paper.pdf: exists; PDF validation skipped because PDF tools are unavailable')
        return
    info = subprocess.run(['pdfinfo', pdf], capture_output=True, text=True).stdout
    pages = int(re.search(r'Pages:\s+(\d+)', info).group(1))
    if pages < 10:
        fail(f'paper/OxyDrop_paper.pdf has {pages} pages (expected >= 10)')
    txt = subprocess.run(['pdftotext', pdf, '-'], capture_output=True, text=True).stdout
    pt = pd.read_csv(os.path.join(PHOTON, 'TABLE.csv'), dtype={'level': str})
    d0 = pt[(pt.model == 'distill2') & (pt.level == '0')].iloc[0]
    for needle in (f3(d0.tm_bacc), 'Abstract', 'not a medical device'):
        if needle not in txt:
            fail(f'paper/OxyDrop_paper.pdf looks stale: "{needle}" not found')
    print(f'paper/OxyDrop_paper.pdf: {pages} pages')


def main():
    rendered = check_render()
    check_independent(rendered)
    check_model_metadata()
    check_templates()
    check_traceable(rendered)
    check_style()
    check_pdf()
    for w in warns:
        print('WARN', w)
    pend = N.pending_report()
    print('pending sections (rendered as PENDING blocks):', [k for k, v in pend.items() if v] or 'none')
    if fails:
        print(f'CHECK CLAIMS FAIL ({len(fails)})')
        return 1
    print('CHECK CLAIMS PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
