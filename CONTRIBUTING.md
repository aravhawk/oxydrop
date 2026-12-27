# Contributing to OxyDrop

OxyDrop is a research prototype and a reproducibility package for a paper, so changes should keep the committed results, generated documents and manuscript consistent. Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

This repository is archived and read-only. Issues and pull requests cannot be opened while it stays archived.

## Setup

Use Python 3.12 or newer. From the repository root:

```bash
python -m pip install -e ".[dev]"          # core evaluation, figures and tests
python -m pip install -e ".[ml,onnx,dev]"  # full validation and training (PyTorch, XGBoost, LightGBM, ONNX, WFDB)
```

## Before opening a pull request

The `reproducibility` workflow runs these checks on every push and pull request:

```bash
python scripts/check_artifacts.py
python scripts/render_docs.py --check
pytest python/oxydrop_ml/tests -q
python scripts/check_claims.py
```

- Keep each change focused and describe what it changes and why.
- Add or update tests for behavior changes in the signal-processing or model code.
- `README.md` and `MODEL.md` are generated from `docs/templates/README.md.in` and `docs/templates/MODEL.md.in` by `scripts/render_docs.py`. Edit the templates, then re-render, and do not hand-type result numbers.
- If results change, regenerate the affected tables and figures as described in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
- Respect the dataset and weight terms in [DATA_LICENSES.md](DATA_LICENSES.md) and [models/WEIGHTS_LICENSE.md](models/WEIGHTS_LICENSE.md). Do not commit raw restricted datasets or per-person demographic data.

## Reporting bugs

Report bugs in the [issue tracker](https://github.com/aravhawk/oxydrop/issues) with the command you ran, the Python version and the output. Do not attach participant data.

Never report security vulnerabilities in a public issue or pull request. Follow [SECURITY.md](SECURITY.md).

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE), subject to the separate terms it records for certain model weights and third-party data.
