import numpy as np
import pandas as pd
import pytest

from oxydrop_ml.data import openox_align
from oxydrop_ml.data.openox_align import choose_lag, ppg_hr, trailing_mean


def test_choose_lag_recovers_reference_delay():
    rng = np.random.default_rng(3)
    n = 500
    t = np.arange(n)
    ppg = 72 + 8 * np.sin(2 * np.pi * t / 170.0) + 0.15 * rng.normal(size=n)
    lag = 7
    ref = np.full(n, np.nan)
    ref[lag:] = ppg[:-lag] + 0.1 * rng.normal(size=n - lag)
    out = choose_lag(ppg, ref, grid=range(-15, 16))
    assert out['lag'] == lag
    assert out['corr'] > 0.95
    assert out['margin'] > 0


def test_choose_lag_rejects_independent_series():
    rng = np.random.default_rng(4)
    out = choose_lag(rng.normal(size=300), rng.normal(size=300), grid=range(-10, 11))
    assert abs(out['corr']) < 0.4


def test_ppg_hr_recovers_synthetic_rate():
    fs = 30
    n = 60 * fs
    t = np.arange(n) / fs
    red = 1000 + 80 * np.sin(2 * np.pi * 1.2 * t)
    ir = 1100 + 90 * np.sin(2 * np.pi * 1.2 * t + 0.05)
    hr = ppg_hr(red, ir, fs)
    assert np.isfinite(hr[10:]).all()
    assert abs(np.nanmedian(hr) - 72.0) < 0.5



def test_trailing_mean_uses_window_endpoints():
    x = np.arange(1.0, 13.0)
    y = trailing_mean(x, win=10, min_valid=10)
    assert np.isnan(y[9])
    assert y[10] == np.mean(np.arange(1.0, 11.0))
    assert y[11] == np.mean(np.arange(2.0, 12.0))



def _mock_one_encounter(monkeypatch, tmp_path):
    raw = tmp_path / 'raw'
    hea = raw / 'waveforms' / 'a' / 'e_ppg.hea'

    def fake_glob(pattern):
        if pattern.endswith('_ppg.hea'):
            return [str(hea)]
        return [str(raw / 'waveforms' / 'a' / 'e_2hz.csv')]

    x = 70 + 5 * np.sin(np.arange(400) / 12.0)
    monkeypatch.setattr(openox_align.glob, 'glob', fake_glob)
    monkeypatch.setattr(openox_align, 'read_ppg', lambda base: dict(red=np.ones(12000), ir=np.ones(12000), fs=30.0, tod=0.0))
    monkeypatch.setattr(openox_align, 'load_ref', lambda path: pd.DataFrame({'t': [0.0]}))
    monkeypatch.setattr(openox_align, 'ref_cols', lambda d: {'hr': ['hr']})
    monkeypatch.setattr(openox_align, 'ref_median', lambda d, cols, lo, hi: x)
    monkeypatch.setattr(openox_align, 'per_second', lambda vals, tt, n: x[:n])
    monkeypatch.setattr(openox_align, 'ppg_hr', lambda red, ir, fs: x)
    return raw


def test_generate_writes_valid_alignment(monkeypatch, tmp_path):
    raw = _mock_one_encounter(monkeypatch, tmp_path)
    out = tmp_path / 'align.csv'
    ans = openox_align.generate(str(raw), str(out), min_overlap=30, min_margin=0.0)
    assert out.exists()
    assert ans['corr'].notna().any()


def test_limited_generate_requires_explicit_output(monkeypatch, tmp_path):
    raw = _mock_one_encounter(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match='explicit --out'):
        openox_align.generate(str(raw), limit=1)


@pytest.mark.parametrize('limit,out', [(1, 'active.csv'), (0, None), (-1, 'debug.csv')])
def test_diagnostic_run_rejects_active_output_or_invalid_limit(monkeypatch, tmp_path, limit, out):
    raw = _mock_one_encounter(monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    active = tmp_path / 'active.csv'
    active.write_text('existing alignment')
    monkeypatch.setenv('OXY_OPENOX_ALIGN', str(active))
    with pytest.raises(ValueError, match='--limit'):
        openox_align.generate(str(raw), out, limit=limit)
    assert active.read_text() == 'existing alignment'


def test_diagnostic_write_preserves_existing_neighbor(monkeypatch, tmp_path):
    raw = _mock_one_encounter(monkeypatch, tmp_path)
    out = tmp_path / 'debug.csv'
    neighbor = tmp_path / 'debug.csv.tmp'
    neighbor.write_text('unrelated data')
    openox_align.generate(str(raw), str(out), limit=1)
    assert out.exists() and neighbor.read_text() == 'unrelated data'
