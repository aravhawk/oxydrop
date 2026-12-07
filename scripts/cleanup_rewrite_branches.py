#!/usr/bin/env python3
"""Delete pre-rewrite remote branches only at their inventoried object IDs.

This helper is intentionally conservative: every deletion uses a per-ref
force-with-lease check, and the first failure stops the cleanup so an advanced
branch is never discarded silently.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REMOTE = 'rewrite-origin'
REF_RE = re.compile(r'refs/heads/(.+)')
SHA_RE = re.compile(r'[0-9a-f]{40}\Z')


def read_inventory(path: Path) -> list[tuple[str, str]]:
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise ValueError(f'cannot read branch inventory {path}: {exc}') from exc
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or not SHA_RE.fullmatch(parts[0]) or not REF_RE.fullmatch(parts[1]):
            raise ValueError(f'{path}:{lineno}: expected "<40-hex-sha> refs/heads/<branch>"')
        sha, ref = parts
        if ref in seen:
            raise ValueError(f'{path}:{lineno}: duplicate ref {ref}')
        seen.add(ref)
        entries.append((sha, ref))
    if not entries:
        raise ValueError(f'{path}: branch inventory is empty')
    if 'refs/heads/main' not in seen:
        raise ValueError(f'{path}: inventory does not contain refs/heads/main')
    return entries


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f'usage: {argv[0]} /path/to/branch-inventory.txt', file=sys.stderr)
        return 2
    try:
        entries = read_inventory(Path(argv[1]))
    except ValueError as exc:
        print(f'STOP: {exc}', file=sys.stderr)
        return 2

    for sha, ref in entries:
        branch = REF_RE.fullmatch(ref)
        if branch is None or branch.group(1) == 'main':
            continue
        name = branch.group(1)
        cmd = [
            'git',
            'push',
            f'--force-with-lease={ref}:{sha}',
            REMOTE,
            '--delete',
            name,
        ]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(
                f'STOP: deletion of {name} was rejected or failed. Back up and inspect that branch '
                'before any further cleanup; do not bypass the lease without owner approval.',
                file=sys.stderr,
            )
            return 1

    print('All stale non-main branches deleted; topic branches may now be recreated.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
