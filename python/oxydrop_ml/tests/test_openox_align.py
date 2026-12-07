import numpy as np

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
