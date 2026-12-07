#!/usr/bin/env python3
"""Verify the approved OxyDrop history rewrite without storing sensitive literals here."""
import subprocess
import sys
from pathlib import Path

FORBIDDEN_PATHS = [
    'results/scores/demographics.csv',
    'results/subgroups_per_person.csv',
    'results/ml/baselines_P1_skin.csv',
    'results/ml/baselines_P3_perperson.csv',
    'results/mths_spo2/per_person.csv',
    'docs/REVIEW_RESPONSE.md',
    'docs/WRITEUP.md',
    'docs/templates/WHITEPAPER.md.in',
    'WHITEPAPER.md',
    'paper/oxydrop_photon.tex',
    'paper/oxydrop_photon.pdf',
    'scripts/export_scores.py',
]
REGEXES = [r'20-year-' + 'old', r'African American/' + 'Black', r'P2 \(the only dark-skinned ' + 'participant\)']


def commits():
    return subprocess.check_output(['git', 'rev-list', '--all'], text=True).split()


def main():
    repl = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    literals = []
    if repl and repl.exists():
        for line in repl.read_text().splitlines():
            if line.startswith('literal:'):
                literals.append(line.split('==>', 1)[0].split(':', 1)[1])
    failures = []
    cs = commits()
    for path in FORBIDDEN_PATHS:
        present = [c[:12] for c in cs if subprocess.run(['git', 'cat-file', '-e', f'{c}:{path}'], capture_output=True).returncode == 0]
        if present:
            failures.append(f'forbidden path still exists in {len(present)} commits: {path}')
    mths_hits = []
    for c in cs:
        probe = subprocess.run(['git', 'grep', '-I', '-E', r'mths_[0-9]+', c], capture_output=True, text=True)
        lines = [x for x in probe.stdout.splitlines() if not x.split(':', 2)[1].startswith('python/oxydrop_ml/tests/')]
        if lines:
            mths_hits.append(c[:12])
    if mths_hits:
        failures.append(f'numeric MTHS ids remain outside synthetic tests in {len(mths_hits)} commits: {mths_hits[:5]}')
    for pat in REGEXES:
        hits = []
        for c in cs:
            probe = subprocess.run(['git', 'grep', '-I', '-E', pat, c], capture_output=True, text=True)
            if probe.stdout:
                hits.append(c[:12])
        if hits:
            failures.append(f'pattern {pat!r} remains in {len(hits)} commits: {hits[:5]}')
    for lit in literals:
        hits = []
        for c in cs:
            probe = subprocess.run(['git', 'grep', '-I', '-F', lit, c], capture_output=True, text=True)
            if probe.stdout:
                hits.append(c[:12])
        if hits:
            failures.append('a private replacement literal remains in history')
    if failures:
        print('\n'.join(failures))
        return 1
    print(f'history rewrite verification passed across {len(cs)} commits')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
