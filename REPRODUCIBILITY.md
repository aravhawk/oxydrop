# Reproducibility

This repository distinguishes three levels of reproduction:

1. **Clean-checkout validation**: verify committed artifacts, re-render generated inputs, run tests, and rebuild the paper from files already in the repository.
2. **Table regeneration**: recompute evaluation summaries from the committed per-window score files.
3. **Training or raw-data regeneration**: rerun data-dependent pipelines. This requires the external datasets described in `python/oxydrop_ml/data/README.md` and `DATA_LICENSES.md`; raw credentialed data are not redistributed.

## Environment

Use Python 3.12 or newer. The full validation environment is:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -e ".[ml,onnx,dev]"
```

The `ml` extra includes PyTorch, XGBoost, LightGBM, PyArrow, and WFDB. WFDB is required for the OpenOximetry reader even when OpenOximetry itself is unavailable.

For paper validation on Ubuntu or Debian install:

```bash
sudo apt-get update
sudo apt-get install -y latexmk texlive-latex-recommended texlive-latex-extra \
  texlive-fonts-recommended texlive-fonts-extra texlive-plain-generic \
  texlive-publishers tex-gyre poppler-utils
```

`texlive-fonts-extra` supplies `newtx`; `tex-gyre` supplies the TeX Gyre font metrics; `texlive-plain-generic` supplies `binhex.tex`; `texlive-publishers` supplies IEEEtran; `poppler-utils` supplies `pdfinfo` and `pdftotext` for the paper staleness checks.

## Clean-checkout validation

Use a full Git clone rather than a shallow (`--depth 1`) checkout: the generated documentation resolves the commit that first added `python/oxydrop_ml/PREREGISTRATION.md`.

Run these from the repository root:

```bash
python scripts/check_artifacts.py
python scripts/render_docs.py --check
pytest python/oxydrop_ml/tests -q
```

`check_artifacts.py` verifies the JSON members, hybrid weights, ONNX export, conformal artifact, byte counts, and SHA-256 digests listed in `results/ml/FINAL_MODEL.json`. It cannot verify training checkpoint hashes in a clean checkout because those checkpoints are private training provenance rather than committed artifacts.

`check_claims.py` additionally checks that the committed paper PDF matches the committed result tables:

```bash
python scripts/check_claims.py
```

If the PDF tools are unavailable, the command prints exactly which PDF checks were skipped. Install `poppler-utils` for the complete check.

## Regenerate photon summary tables

The summary tables are deterministic functions of `results/photon/scores/*.csv` and `results/scores/windows.csv`:

```bash
rm -rf /tmp/photon_eval
mkdir -p /tmp/photon_eval
(cd python && python -m oxydrop_ml.photon.evalkit --only-from ../results/photon/EVIDENCE_MODELS.txt --out /tmp/photon_eval)
diff -u results/photon/TABLE.csv /tmp/photon_eval/TABLE.csv
diff -u results/photon/STRESS.csv /tmp/photon_eval/STRESS.csv
diff -u results/photon/TABLE.md /tmp/photon_eval/TABLE.md
```

The command recomputes exactly the committed evidence-chain model rows with the shared 2,000-draw person bootstrap. `--only-from` with the explicit evidence manifest is required because `results/photon/scores/` also contains superseded pre-correction development files that `results/photon/HARNESS.md` excludes from current evidence. It takes about one minute on a modern CPU. To update the committed summaries intentionally, copy the regenerated files back into `results/photon/`.

## Regenerate manuscript figures

`scripts/make_photon_figs.py` regenerates the documentation PNGs and `scripts/make_ieee_figs.py` regenerates the three paper PDF result figures (`fig_bar.pdf`, `fig_reliability.pdf`, `fig_stress_gain.pdf`) directly from `results/photon/TABLE.csv` and the PhotonDistill2 L0 score file:

```bash
python scripts/make_photon_figs.py
python scripts/make_ieee_figs.py
```

## Regenerate manuscript inputs

`paper/make_numbers.py` is the sole generator of `paper/numbers.tex` and `paper/tables/*.tex` from `results/photon/TABLE.csv`, `results/photon/WINNER3.csv`/`WINNER2.md`, and `results/photon/NULLS.csv`:

```bash
rm -rf /tmp/paper_numbers
python paper/make_numbers.py --winner distill2 --locked --out /tmp/paper_numbers
diff -u paper/numbers.tex /tmp/paper_numbers/numbers.tex
diff -r paper/tables /tmp/paper_numbers/tables
```

Use `--winner distill2 --locked` for the locked round-three manuscript. Without `--locked`, the generator enables the draft banner. The generated inputs deliberately contain no branch, commit, or dirty-tree metadata, so a clean-checkout regeneration is byte reproducible.

## Rebuild the paper

```bash
cd paper
latexmk -pdf -interaction=nonstopmode OxyDrop_paper.tex
```

The PDF is committed because it is the manuscript artifact under review. Rebuilding it should be reserved for intentional manuscript or generated-input changes; minor PDF byte differences can arise from TeX engine and font versions even when the visible document is unchanged.

## Reproduce figures

```bash
python scripts/make_photon_figs.py
python scripts/make_ml_figs.py
```

These scripts use committed result tables and do not require raw datasets.

## Raw-data and training pipelines

The original training stages require external datasets and cache locations:

```bash
bash scripts/reproduce_ml.sh <stage>
```

See `python/oxydrop_ml/data/README.md` for dataset locations and access constraints. OpenOximetry is credentialed PhysioNet data: raw files and row-level derived arrays must remain outside the repository. The OpenOximetry clock-alignment CSV is an input artifact (`OXY_OPENOX_ALIGN`, default `$OXY_DATA/openox_align.csv`); its provenance and schema are documented in `python/oxydrop_ml/data/README.md`.

The legacy Hoffman optics-v2 experiment is intentionally retired rather than reproducible. Its scripts depended on an uncommitted external `pivot/kit.py` module and host-specific paths. The committed CSVs in `results/optics_experiment/` are frozen historical evidence with the caveats in `results/optics_experiment/README.md`.

## Continuous integration

`.github/workflows/reproducibility.yml` runs the clean-checkout validation on every push and pull request. The workflow intentionally does not download private datasets or rerun training.
