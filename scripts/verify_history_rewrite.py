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


def object_paths():
    lines = subprocess.check_output(['git', 'rev-list', '--objects', '--all'], text=True).splitlines()
    return {line.split(' ', 1)[1] for line in lines if ' ' in line}


def grep_lines(cs, pattern, fixed=False):
    lines = []
    mode = '-F' if fixed else '-E'
    for start in range(0, len(cs), 100):
        probe = subprocess.run(
            ['git', 'grep', '-I', mode, pattern, *cs[start:start + 100]],
            capture_output=True,
            text=True,
        )
        if probe.returncode not in (0, 1):
            raise RuntimeError(f'git grep failed for {pattern!r}: {probe.stderr.strip()}')
        lines.extend(probe.stdout.splitlines())
    return lines


def hit_parts(line):
    if len(line) < 42 or line[40] != ':':
        return None, None
    rest = line[41:]
    path = rest.split(':', 1)[0]
    return line[:40], path


def main():
    repl = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    literals = []
    if repl and repl.exists():
        for line in repl.read_text().splitlines():
            if line.startswith('literal:'):
                literals.append(line.split('==>', 1)[0].split(':', 1)[1])
    failures = []
    cs = commits()
    paths = object_paths()
    present = sorted(path for path in FORBIDDEN_PATHS if path in paths)
    for path in present:
        failures.append(f'forbidden path still exists in history: {path}')

    mths_hits = set()
    for line in grep_lines(cs, r'mths_[0-9]+'):
        commit, path = hit_parts(line)
        if commit and path and not path.startswith('python/oxydrop_ml/tests/'):
            mths_hits.add(commit[:12])
    if mths_hits:
        failures.append(f'numeric MTHS ids remain outside synthetic tests in {len(mths_hits)} commits: {sorted(mths_hits)[:5]}')

    for pat in REGEXES:
        hits = {commit[:12] for line in grep_lines(cs, pat) for commit, _ in [hit_parts(line)] if commit}
        if hits:
            failures.append(f'pattern {pat!r} remains in {len(hits)} commits: {sorted(hits)[:5]}')
    for lit in literals:
        hits = {commit[:12] for line in grep_lines(cs, lit, fixed=True) for commit, _ in [hit_parts(line)] if commit}
        if hits:
            failures.append('a private replacement literal remains in history')
    if failures:
        print('\n'.join(failures))
        return 1
    print(f'history rewrite verification passed across {len(cs)} commits')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
