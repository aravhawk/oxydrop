#!/usr/bin/env python3
"""Verify the approved OxyDrop history rewrite without storing sensitive literals here."""
import re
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


def revisions():
    return subprocess.check_output(['git', 'rev-list', '--all'], text=True).split()


def object_paths():
    lines = subprocess.check_output(['git', 'rev-list', '--objects', '--all'], text=True).splitlines()
    paths = {}
    for line in lines:
        oid, sep, path = line.partition(' ')
        if sep:
            paths.setdefault(oid, set()).add(path)
    return paths


def blob_entries(paths):
    oids = sorted(paths)
    if not oids:
        return []
    probe = subprocess.run(
        ['git', 'cat-file', '--batch-check'],
        input='\n'.join(oids) + '\n',
        capture_output=True,
        text=True,
        check=True,
    )
    blobs = []
    for line in probe.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == 'blob':
            blobs.append((parts[0], int(parts[2])))
    return blobs


def iter_text_blobs(paths):
    blobs = blob_entries(paths)
    if not blobs:
        return
    proc = subprocess.Popen(['git', 'cat-file', '--batch'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for oid, size in blobs:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write((oid + '\n').encode())
            proc.stdin.flush()
            header = proc.stdout.readline().split()
            if len(header) < 3 or header[1] != b'blob':
                raise RuntimeError(f'git cat-file returned an unexpected object header for {oid}')
            data = proc.stdout.read(size)
            if len(data) != size or proc.stdout.read(1) != b'\n':
                raise RuntimeError(f'git cat-file returned truncated object data for {oid}')
            if b'\0' not in data[:8000]:
                yield oid, paths[oid], data
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait()


def main():
    repl = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    literals = []
    if repl and repl.exists():
        for line in repl.read_text().splitlines():
            if line.startswith('literal:'):
                literals.append(line.split('==>', 1)[0].split(':', 1)[1].encode())
    failures = []
    cs = revisions()
    paths = object_paths()
    all_paths = set().union(*paths.values()) if paths else set()
    for path in sorted(path for path in FORBIDDEN_PATHS if path in all_paths):
        failures.append(f'forbidden path still exists in history: {path}')

    regexes = [(pat, re.compile(pat.encode())) for pat in REGEXES]
    mths_re = re.compile(rb'mths_[0-9]+')
    mths_hits = set()
    regex_hits = {pat: set() for pat, _ in regexes}
    literal_hits = {lit: set() for lit in literals}
    for oid, blob_paths, data in iter_text_blobs(paths) or ():
        if mths_re.search(data):
            bad = sorted(path for path in blob_paths if not path.startswith('python/oxydrop_ml/tests/'))
            mths_hits.update(bad)
        for pat, compiled in regexes:
            if compiled.search(data):
                regex_hits[pat].update(blob_paths)
        for lit in literals:
            if lit in data:
                literal_hits[lit].update(blob_paths)

    if mths_hits:
        failures.append(f'numeric MTHS ids remain outside synthetic tests, for example: {sorted(mths_hits)[0]}')
    for pat, hits in regex_hits.items():
        if hits:
            failures.append(f'pattern {pat!r} remains in history, for example: {sorted(hits)[0]}')
    if any(literal_hits.values()):
        failures.append('a private replacement literal remains in history')
    if failures:
        print('\n'.join(failures))
        return 1
    print(f'history rewrite verification passed across {len(cs)} commits')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
