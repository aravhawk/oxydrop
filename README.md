<!-- GENERATED from docs/templates/README.md.in by scripts/render_docs.py. Edit the template, not this file. -->
# OxyDrop

**Phone-Camera Hypoxemia Screening Under a Distant Flash: A Leave-One-Person-Out Evaluation With a Simulated Optical Stress Test**

Arav Jain, Heram Nagabhairu, Aarush Divakarla (Bentonville High School)

**Paper:** [paper/OxyDrop_paper.pdf](paper/OxyDrop_paper.pdf) | **Model Card:** [MODEL.md](MODEL.md) | **Reproducibility:** [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | **Data & Weights Licences:** [DATA_LICENSES.md](DATA_LICENSES.md)

> **Research prototype, not a medical device.** OxyDrop does not measure SpO2, does not diagnose, and is evaluated on six induced-hypoxemia participants from a single phone model. Never use it in place of a pulse oximeter or clinical care.

## Overview

OxyDrop is a reproducible evaluation harness, optical stress-test simulator, and lightweight screening model for assessing baseline-relative low-oxygen screening from smartphone fingertip PPG using a personal 60-second baseline. The evaluation label is reference SpO2 below 90%, but neither the model output nor the app measures absolute SpO2.

- **Evaluation harness (`python/oxydrop_ml/photon/`):** strict leave-one-person-out (LOSO) cross-validation with nested inner-fold selection, time-matched balanced accuracy (TM) that reduces, but does not eliminate, the elapsed-time shortcut of staircase protocols (only predictors constant within each scored time bin are guaranteed chance-level TM), 2,000-draw person-bootstrap 95% intervals with paired differences against a fixed baseline, and label-permutation null controls.
- **Simulated distant-flash stress test (`PhotonTwin`):** band-integrated diffusion-theory forward model (Farrell et al., 1992; Prahl, 1998; Jacques, 1998; Jiang et al., 2013) modelling flash-to-lens separation across five in-family levels (L1 to L5) and one out-of-family level (X1) excluded from all training priors.
- **Models (`python/oxydrop_ml/`, `models/`):**
  - **PhotonDistill2** (primary distilled model): 3-seed MLP ensemble (widths 32, 2,435 parameters) on 39 causal window features (baseline-relative physiological and respiratory features, plus absolute signal-quality features), distilled fold-internally from the logistic chain on clean windows and a 3-feature DC-colour regression on simulated distant-flash copies, with a learned abstention head (JSON and ONNX exports).
  - **Logistic chain v1/v2** (`python/oxydrop/`): 19-feature physiological baseline (62 parameters).
  - **OxyNet + Hybrid** (`python/oxydrop_ml/model.py`): 167,588-parameter self-supervised 1D residual CNN and Mondrian conformal abstention experiments.

![PhotonDistill2 architecture](docs/figures/photon_architecture.png)

## Headline Results

All results are leave-one-person-out on the six hypoxic participants of the UW Hoffman dataset (12 recordings, 5,644 scored windows), reporting time-matched balanced accuracy (TM) with 95% person-bootstrap intervals and paired differences against the logistic chain baseline (`results/photon/TABLE.csv`):

| Model | Clean light (L0) | Paired diff vs chain (L0) | Simulated stress L4 (diff vs chain) | Simulated stress X1, out-of-family (diff vs chain) |
| :--- | ---: | ---: | ---: | ---: |
| Logistic chain v1 (baseline) | 0.796 [0.636, 0.857] | reference | 0.559 | 0.489 |
| DC-colour LR (3 features, no network) | 0.744 [0.543, 0.848] | -0.052 [-0.155, 0.043] | 0.641 (+0.082 [-0.012, 0.191]) | 0.630 (+0.141 [-0.026, 0.232]) |
| **PhotonDistill2 (primary, CPU)** | **0.756 [0.601, 0.814]** | **-0.040 [-0.092, -0.003]** | **0.705 (+0.146 [0.025, 0.239])** | **0.684 (+0.195 [0.022, 0.309])** |

**Key findings and negative results:**

- **No model beats the logistic chain on clean light.** PhotonDistill2 loses narrowly to the chain (paired -0.040 [-0.092, -0.003], 2/6 people better).
- **Simulated distant-flash robustness.** Under simulated distant flash, PhotonDistill2 outperforms the chain by +0.146 [0.025, 0.239] at L4, +0.178 [0.020, 0.258] at L5, and +0.195 [0.022, 0.309] at out-of-family X1 (6/6 people better at L4 and 5/6 at X1), while abstaining more as signal quality drops. However, a 3-feature DC-colour logistic regression explains most of this robustness without a neural network.
- **Earlier CNN and conformal experiments (`MODEL.md`):** On the pre-registered P1 task, the nested hybrid (0.779 [0.638, 0.831], paired -0.017 [-0.103, 0.069]) and OxyNet CNN alone (0.739 [0.574, 0.811], 3-seed ensemble 0.754) tie the logistic chain (0.796 [0.635, 0.856]); a chain refit with the same nested levers scores 0.816. OpenOximetry warm-up is the primary driver of CNN skill (0.739 vs 0.577 without it). Split conformal coverage holds roughly pooled but fails per person.
- **Limitations:** The low-oxygen dataset has 6 people (1 dark-skinned) on 1 phone model; the stress test is a simulation and real distant-flash phones are untested; round-2 and round-3 models were designed after earlier held-out results had been seen (Amendments 6 to 8); baseline-relative scoring cannot detect hypoxemia already present during the first minute; exercise causes high false-positive rates.

![Simulated distant-flash stress curve](docs/figures/photon_stress_curve.png)

## Quick Start

Install the Python package (Python 3.12+):

```bash
pip install -e ".[dev]"          # core evaluation, figures, and tests
pip install -e ".[ml,onnx,dev]"  # full validation/training (PyTorch, XGBoost, LightGBM, ONNX, WFDB)
```

Verify artifacts and documentation claims against the committed result tables:

```bash
python scripts/check_artifacts.py
python scripts/render_docs.py --check
python scripts/check_claims.py
```

Run the unit tests:

```bash
pytest python/oxydrop_ml/tests -q
```

Reproduce the evaluation harness, figures, and paper:

```bash
# Regenerate paper figures from committed results
python scripts/make_photon_figs.py
python scripts/make_ml_figs.py

# Regenerate manuscript inputs and rebuild the paper PDF (TeX requirements: REPRODUCIBILITY.md)
python paper/make_numbers.py --winner distill2 --locked
cd paper && latexmk -pdf -interaction=nonstopmode OxyDrop_paper.tex

# Re-run full training stages (requires downloaded datasets; see python/oxydrop_ml/data/README.md)
bash scripts/reproduce_ml.sh <stage>
```

## Agent setup

Paste this into Claude Code, Codex, Grok Bot or another coding agent:

```text
Set up OxyDrop from https://github.com/aravhawk/oxydrop.git and verify it.

1. git clone https://github.com/aravhawk/oxydrop.git && cd oxydrop
2. Check that python3 --version is 3.12 or newer. Create a virtual environment
   and activate it.
3. python -m pip install -e ".[dev]"
   No API keys, .env file or environment variables are needed.
4. python scripts/check_artifacts.py
   python scripts/render_docs.py --check
   pytest python/oxydrop_ml/tests -q
   python scripts/check_claims.py
   All four must pass.
Report any step that fails with its output. Do not edit source files, tests,
committed results or generated documents.
```

## Repository Structure

```
paper/          LaTeX source (OxyDrop_paper.tex), BibTeX (oxydrop_ieee_refs.bib), generated tables, and compiled PDF
python/         oxydrop/ (signal processing, HR estimation, logistic chain v1/v2) and oxydrop_ml/ (data pipeline,
                OxyNet CNN, PhotonTwin forward model, PhotonDistill2, LOSO harness, pre-registration and amendments)
models/         Exported model weights (distill.json, weights.json, conformal.json, hybrid_weights.json,
                hybrid_R_s0..2.json, oxynet.onnx) and WEIGHTS_LICENSE.md
results/        Committed evaluation tables and per-window out-of-fold score CSVs (results/photon/, results/ml/)
scripts/        Reproducibility pipelines, figure generators, template renderer, and claim verification
docs/           Figures, templates (README.md.in, MODEL.md.in), and technical notes (ENGINEERED_CHAIN.md,
                HR_VALIDATION.md, SPO2_OPTICS.md)
tests/fixtures/ Reference fixtures and two MIT-licensed Hoffman sample recordings for numerical parity tests
```

## Datasets and Licensing

Code in this repository is licensed under the [MIT License](LICENSE). Raw datasets are not redistributed; two MIT-licensed Hoffman mean-RGB traces are included as parity fixtures. Full provenance, access requirements, and usage constraints are documented in [DATA_LICENSES.md](DATA_LICENSES.md). For the small cohorts, the public release is aggregate-only for restricted datasets and keeps Hoffman person-level results separate from demographic attributes. It does not republish Hoffman age, sex, ethnicity, skin-tone colour or subject-level demographic/performance joins; cohort-level composition is in `results/SUBGROUPS.md` and demographic-free held-out performance is in `results/table_b_per_person.csv`.

- **UW Hoffman et al. (2022)** (MIT): 6 participants, 12 fingertip recordings, pulse-oximeter SpO2 reference.
- **BUT PPG v2.0** (CC BY 4.0): 3,840 smartphone PPG clips from 38 participants with ECG reference for heart-rate validation.
- **MTHS** (CC BY-NC-ND 4.0, non-commercial research): 62 participants, normoxic fingertip video; aggregates only.
- **OpenOximetry** (PhysioNet credentialed): contact red/IR PPG with arterial SaO2 and skin-tone metadata; used for CNN pretraining and held-out skin-tone analysis; aggregates only.
- **PhysioNet PTT-PPG, BIDMC, apnoea neck PPG, and moshekam exercise PPG** (dataset-specific terms; moshekam is MIT): unlabeled pretraining windows and exercise false-alarm evaluation.

The logistic chain (`models/weights.json`) and PhotonDistill2 (`models/distill.json`, `results/photon/distill2_weights.json`) are fit on Hoffman data (MIT) only. The earlier CNN weights (`models/hybrid_R_s*.json`, `models/oxynet.onnx`) were trained on MTHS and OpenOximetry and are **not** under the MIT license; their redistribution rights are unresolved and no reuse or redistribution licence is granted; exclude them from submission packages unless the rights holders confirm permission (see [models/WEIGHTS_LICENSE.md](models/WEIGHTS_LICENSE.md) and [DATA_LICENSES.md](DATA_LICENSES.md)).

## Citation

If you use this code, evaluation harness, or paper, please cite:

```bibtex
@misc{jain2026oxydrop,
  title  = {Phone-Camera Hypoxemia Screening Under a Distant Flash: A Leave-One-Person-Out Evaluation With a Simulated Optical Stress Test},
  author = {Jain, Arav and Nagabhairu, Heram and Divakarla, Aarush},
  year   = {2026},
  url    = {https://github.com/aravhawk/oxydrop}
}
```

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and pull request checks, [SECURITY.md](SECURITY.md) for private vulnerability reporting, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Code is licensed under the [MIT License](LICENSE), with separate terms for certain model weights and third-party data as described above.
