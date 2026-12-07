# Git-history rewrite plan for the public release

**Status: proposed only. Do not execute until Arav explicitly approves a history rewrite and force-push.** The current-tree cleanup is in the associated pull request; deleting files there does not remove copies already present in public Git history.

This plan rewrites history to remove committed per-person data and demographic/performance joins. It intentionally does **not** decide the separate CNN-weight rights question: those files are excluded from submission packages unless the relevant rights holders confirm permission in writing. If the owner decides that the weights must also be removed, make that a separately approved follow-up rewrite or removal commit.

## Scope established by the history audit

At minimum, history contains these sensitive release artifacts:

- `results/ml/baselines_P3_perperson.csv`: 366 MTHS rows across 61 people in the newest historical blob inspected.
- `results/ml/baselines_P2_perperson.csv`: 620 MTHS rows across 62 people in the newest sensitive historical blob inspected.
- `results/ml/hr_vote_per_subject.csv`: 492 MTHS rows across 62 people in the newest sensitive historical blob inspected.
- `results/mths_spo2/per_person.csv`: 62 MTHS rows/people before removal.
- `results/ml/FINAL_MODEL.json` and `results/ml/HR_VOTE.md`: historical MTHS subject identifiers or identifier-linked outlier metrics.
- `results/scores/demographics.csv`, `results/subgroups_per_person.csv`, `results/SUBGROUPS.md`, `results/ml/baselines_P1_skin.csv`, and historical `results/ml/BASELINES.md`: Hoffman demographic values or singleton demographic/performance joins.
- Historical copies of the README/model documentation and several explanatory documents linked the sole dark-skinned Hoffman participant to an identifier or performance. Mixed-use paths are purged through history and their safe current versions restored as one final commit.

Synthetic numeric MTHS-style examples in tests are not data rows and are allowed to remain; the verifier ignores that test-only namespace while checking that no numeric MTHS identifier remains elsewhere.

## Exact proposed procedure

Run from a machine with Python 3 and `git-filter-repo` installed (`python3 -m pip install --user git-filter-repo`). The example uses `/tmp`; choose a scratch directory that is not itself public.

```bash
# 0. Start only after the current-tree cleanup PR is merged and main is the intended release tree.
#    Arav must first freeze pushes for the rewrite window, for example by temporarily removing write access.
#    Making the repository private is not sufficient by itself because authorized collaborators can still push.
umask 077
git clone --mirror https://github.com/aravhawk/oxydrop.git /tmp/oxydrop-pre-rewrite-backup.git
git clone --no-single-branch https://github.com/aravhawk/oxydrop.git /tmp/oxydrop-rewrite-work
cd /tmp/oxydrop-rewrite-work
git checkout main
git rev-parse HEAD | tee /tmp/oxydrop-rewrite-base.txt
```

Create the path list exactly as follows:

```bash
cat > /tmp/oxydrop-history-purge-paths.txt <<'EOF'
results/scores/demographics.csv
results/subgroups_per_person.csv
results/SUBGROUPS.md
results/ml/baselines_P1_skin.csv
results/ml/baselines_P2_perperson.csv
results/ml/baselines_P3_perperson.csv
results/ml/hr_vote_per_subject.csv
results/mths_spo2/per_person.csv
results/ml/BASELINES.md
results/ml/HR_VOTE.md
results/ml/FINAL_MODEL.json
README.md
MODEL.md
docs/templates/README.md.in
docs/templates/MODEL.md.in
docs/ENGINEERED_CHAIN.md
docs/SPO2_OPTICS.md
docs/REVIEW_RESPONSE.md
docs/WRITEUP.md
docs/templates/WHITEPAPER.md.in
WHITEPAPER.md
paper/OxyDrop_paper.tex
paper/OxyDrop_paper.pdf
paper/oxydrop_photon.tex
paper/oxydrop_photon.pdf
python/oxydrop_ml/amendments/AMENDMENT_6_photon.md
python/oxydrop_ml/photon/winner.py
results/photon/WINNER.md
results/photon/twin_inverse_log.md
scripts/optics_experiment.py
scripts/make_eval.py
scripts/export_scores.py
python/oxydrop_ml/baselines/p1.py
python/oxydrop_ml/baselines/report.py
results/optics_experiment/run_log_hoffman.txt
EOF
```

Export the safe, current versions of mixed-use paths before rewriting. Files absent in the cleaned-up tree stay absent.

```bash
rm -rf /tmp/oxydrop-restore && mkdir -p /tmp/oxydrop-restore
python3 - <<'PY'
import subprocess
from pathlib import Path
for path in Path('/tmp/oxydrop-history-purge-paths.txt').read_text().splitlines():
    probe = subprocess.run(['git', 'show', f'HEAD:{path}'], capture_output=True)
    if probe.returncode == 0:
        out = Path('/tmp/oxydrop-restore') / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(probe.stdout)
PY
```

Generate the private replacement file. It extracts literal Hoffman skin-tone colour values from the pre-rewrite history at runtime, so those literals are not committed in this plan. The per-person rows and joins are removed by the path purge; these replacements are a belt-and-suspenders redaction for any colour literal outside those paths. Keep the output private and delete it after verification.

```bash
python3 scripts/prepare_history_redactions.py /tmp/oxydrop-history-replacements.private.txt
chmod 600 /tmp/oxydrop-history-replacements.private.txt
```

Run the rewrite:

```bash
git filter-repo --force \
  --invert-paths --paths-from-file /tmp/oxydrop-history-purge-paths.txt \
  --replace-text /tmp/oxydrop-history-replacements.private.txt
```

Restore the safe current files as one new commit on top of the sanitized history:

```bash
cp -a /tmp/oxydrop-restore/. .
python3 scripts/ml_numbers.py
python3 scripts/render_docs.py
(cd paper && latexmk -g -pdf -interaction=nonstopmode -halt-on-error OxyDrop_paper.tex)
git add -A
git commit -m "Restore sanitized public release files"
```

Verify before any push. The verifier checks every commit in the rewritten repository for forbidden paths, numeric MTHS identifiers, identifier-linked Hoffman references, and the private literal values in the generated replacement file.

```bash
python3 scripts/verify_history_rewrite.py /tmp/oxydrop-history-replacements.private.txt
python3 scripts/render_docs.py --check
python3 scripts/check_claims.py
python3 -m pytest python/oxydrop_ml/tests -q
```

Then compare the final tree to the approved pre-rewrite release tree. It should differ only in the restoration commit metadata and regenerated embedded commit hashes:

```bash
git ls-tree -r --full-tree HEAD | sort > /tmp/oxydrop-post-rewrite-tree.txt
git --git-dir=/tmp/oxydrop-pre-rewrite-backup.git ls-tree -r --full-tree refs/heads/main | sort > /tmp/oxydrop-pre-rewrite-tree.txt
diff -u /tmp/oxydrop-pre-rewrite-tree.txt /tmp/oxydrop-post-rewrite-tree.txt || true
# Inspect the diff: it should be limited to regenerated embedded commit hashes and the restoration commit metadata.
```

Only after Arav approves the exact force-push, update the public remote and invalidate old clones:

```bash
git remote add rewrite-origin https://github.com/aravhawk/oxydrop.git || true
# The explicit lease checks that main has not advanced since the approved rewrite base.
git ls-remote --heads rewrite-origin > /tmp/oxydrop-pre-rewrite-branches.txt
BASE=$(cat /tmp/oxydrop-rewrite-base.txt)
git push --force-with-lease=refs/heads/main:$BASE rewrite-origin main:main
git push --force rewrite-origin --tags
# Every other remote branch can reach unsanitized objects, even if someone added commits on top of it.
# Delete all non-main refs captured during the push freeze. The private mirror preserves them for reference.
cleanup_failed=0
while read -r oldsha ref; do
  branch=${ref#refs/heads/}
  [ "$branch" = main ] && continue
  if ! git push --force-with-lease="refs/heads/$branch:$oldsha" rewrite-origin --delete "$branch"; then
    cleanup_failed=1
    break
  fi
done < /tmp/oxydrop-pre-rewrite-branches.txt
if [ "$cleanup_failed" -eq 0 ]; then
  echo 'All stale non-main branches deleted; topic branches may now be recreated.'
else
  echo 'STOP: a branch deletion failed. Back up and inspect that branch before any further cleanup.' >&2
fi
# If a deletion is rejected as stale, stop: a branch advanced after the inventory. Back up and inspect that
# branch before deciding whether to delete it or recreate it; do not bypass the lease without owner approval.
# Only after all deletions succeed, recreate any still-needed topic branches from sanitized main and push them.
# Example: git checkout -b topic-name main && git push rewrite-origin topic-name
shred -u /tmp/oxydrop-history-replacements.private.txt 2>/dev/null || rm -f /tmp/oxydrop-history-replacements.private.txt
```

Keep `/tmp/oxydrop-pre-rewrite-backup.git` private and offline until the rewritten public repository has been verified. Do not publish or redistribute that backup. GitHub forks, clones, cached views, and pull-request refs may still contain the old objects; after the rewrite, ask GitHub Support to clear cached/pull-request objects if the exposure assessment requires it, and treat any already-copied rows as public.

## Expected effect and residual risk

The rewrite removes the direct per-person MTHS tables, MTHS subject identifiers, Hoffman demographic tables, and the historical singleton demographic/performance joins from the repository's rewritten branch and tag history. It does not erase copies in forks, clones, search caches, issue attachments, release assets, or pull-request refs. It also does not grant rights to redistribute restricted datasets or CNN weights derived from them.
