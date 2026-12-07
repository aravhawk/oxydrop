# Frozen optics-v2 experiment outputs

The CSV and text files in this directory are the canonical committed evidence for the legacy Hoffman optics-v2 experiment. They are frozen artifacts, not outputs that can be regenerated from a clean checkout.

The original Hoffman experiment and decision scripts were retired because they depended on an external, uncommitted `pivot/kit.py` module and host-specific raw-data paths. Keeping them in `scripts/` made the repository look reproducible when it was not. `scripts/optics_feats.py` remains because `scripts/mths_spo2.py` uses it for the separately documented MTHS analysis.

Use these files as historical analysis inputs only. `decision_rule.csv` records the pre-specified ship/no-ship arithmetic; `main_table.csv` and `run_log_hoffman.txt` record the nested leave-one-person-out experiment. Because feature design used all six Hoffman people, the optics results are not blind evidence and must not be cited as independent validation.
