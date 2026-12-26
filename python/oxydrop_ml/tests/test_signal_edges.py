from pathlib import Path

import numpy as np
import pytest

from oxydrop import chain, chain_v2, hr
from oxydrop_ml.photon import flashgap


def weights(version):
    return chain.load_weights(Path(__file__).resolve().parents[2] / f'tiny_chain_v{version}_weights.json')


@pytest.mark.parametrize('n', [0, 299])
@pytest.mark.parametrize('model', [chain, chain_v2, flashgap])
def test_short_recording_has_no_windows(model, n):
    rgb = np.zeros((n, 3))
    if model is flashgap:
        t, x = model.rec_features(rgb)
        assert x.shape == (0, len(model.COLS))
    else:
        t, x, *extra = model.deltas(rgb)
        assert x.shape == (0, len(chain.FUSION))
        if model is chain_v2:
            valid, aux = extra
            assert valid.shape == (0,) and valid.dtype == bool and aux.shape == (0, 2)
        assert model.infer(rgb, weights(1 if model is chain else 2)) == []
    assert t.shape == (0,)


@pytest.mark.parametrize('value', [np.nan, np.inf])
@pytest.mark.parametrize('model', [chain, chain_v2])
def test_nonfinite_frame_cannot_poison_causal_filter(model, value):
    rgb = np.full((2100, 3), 100.)
    rgb[20, 0] = value
    with pytest.raises(ValueError, match='finite'):
        model.deltas(rgb)


def test_v1_abstains_on_flat_signal():
    assert chain.infer(np.full((2100, 3), 100.), weights(1))[0][2] == 'unsure'


def test_v2_unlocked_windows_do_not_reweight_calibration(monkeypatch):
    def features(lg, ac, te):
        start = te // 30 - chain.WIN
        return dict.fromkeys(chain.FUSION, start) | {
            '_valid': start in (0, 48, 50, 60), '_hr_est': 70, '_sqi': 1,
        }

    monkeypatch.setattr(chain_v2, 'win_feats', features)
    _, x, valid, _ = chain_v2.deltas(np.full((2100, 3), 100.))
    assert valid[-1] and not valid[1]
    np.testing.assert_array_equal(x[-1], 60 - 48)


@pytest.mark.parametrize('fs,lo', [(10, .85), (0, .85), (np.nan, .85), (30, 0), (30, 4)])
def test_hr_abstains_when_harmonic_search_is_undefined(fs, lo):
    estimate = hr.estimate_hr(np.sin(np.arange(300)), fs=fs, f_lo=lo)
    assert not estimate['valid'] and np.isnan(estimate['hr'])


def test_hr_does_not_report_a_spectral_peak_for_nan_input():
    estimate = hr.estimate_hr(np.full(300, np.nan))
    assert not estimate['valid'] and np.isnan(estimate['hr']) and estimate['sqi'] == 0


def test_v1_missing_calibration_cannot_be_labelled_normal(monkeypatch):
    monkeypatch.setattr(chain, 'win_feats', lambda *args: {})
    rgb = np.arange(2100 * 3).reshape(-1, 3) % 255
    assert chain.infer(rgb, weights(1))[0][2] == 'unsure'
