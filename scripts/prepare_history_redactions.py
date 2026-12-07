#!/usr/bin/env python3
"""Build a private git-filter-repo --replace-text file for the approved history rewrite.

The generated file is intentionally not committed: it contains literal values extracted
from the pre-rewrite history. This script stores no such literal in the repository.
"""
import re
import subprocess
import sys
from pathlib import Path


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'history-replacements.private.txt')
    commits = subprocess.check_output(['git', 'rev-list', '--all'], text=True).split()
    skin_hexes = set()
    for commit in commits:
        probe = subprocess.run(['git', 'show', f'{commit}:results/scores/demographics.csv'], capture_output=True, text=True)
        if probe.returncode == 0:
            skin_hexes.update(re.findall(r'#[0-9A-Fa-f]{6}', probe.stdout))
    lines = []
    lines += [f'literal:{value}==>#REDACT' for value in sorted(skin_hexes)]
    out.write_text('\n'.join(lines) + '\n')
    out.chmod(0o600)
    print(f'wrote {out} with {len(lines)} replacement rules ({len(skin_hexes)} skin-tone colours); keep this file private')


if __name__ == '__main__':
    main()
