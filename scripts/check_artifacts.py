"""Verify committed model artifacts against results/ml/FINAL_MODEL.json.

This checks every file reference that can be validated from the clean checkout:
JSON member payloads, combined hybrid weights, the ONNX export, the legacy v2
quality-chain weights, byte counts, and the conformal artifact digest. Training
checkpoint hashes are provenance for private checkpoints and cannot be checked
without those checkpoints.
"""
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
MANIFEST = os.path.join(ROOT, 'results', 'ml', 'FINAL_MODEL.json')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    errors = []
    checked = []

    def expect_file(label, rel, expected_sha=None, expected_bytes=None):
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            errors.append(f'{label}: missing {rel}')
            return
        if expected_sha is not None:
            got = sha256(path)
            if got != expected_sha:
                errors.append(f'{label}: sha256 mismatch for {rel}: manifest {expected_sha}, file {got}')
        if expected_bytes is not None:
            got = os.path.getsize(path)
            if got != expected_bytes:
                errors.append(f'{label}: byte count mismatch for {rel}: manifest {expected_bytes}, file {got}')
        checked.append(rel)

    with open(MANIFEST, encoding='utf-8') as f:
        final = json.load(f)

    for key, spec in final['files'].items():
        expect_file(f'files.{key}', spec['file'], spec.get('sha256'), spec.get('bytes'))
    for member in final['members']:
        expect_file(f"member {member['family']}_s{member['seed']}", member['file'], member.get('file_sha256'), member.get('bytes'))

    conformal = final['conformal']
    expect_file('conformal', conformal['file'], conformal.get('sha256'))

    if errors:
        for error in errors:
            print('ERROR:', error)
        print(f'artifact check failed ({len(errors)} error(s), {len(set(checked))} file reference(s) readable)')
        return 1
    print(f'artifact check passed ({len(set(checked))} unique files)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
