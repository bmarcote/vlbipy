"""statwt's noise estimate: second differences across the channels, corrected for correlated channels."""
from __future__ import annotations

import numpy as np
import pytest

from vlbipy.solvers.statwt import lag_correlation, noise_factors, row_weights

NROW, NCHAN, NCORR, SIGMA = 4000, 64, 2, 0.1


def correlated_noise(rng, shape, rho1=0.5):
    """Complex noise of per-part sigma SIGMA whose neighbouring channels correlate by ``rho1`` (rho2 = 0): white
    noise smoothed by a two-tap kernel, the way a correlator window couples its channels."""
    a = np.sqrt((1 + np.sqrt(1 - 4 * rho1 ** 2)) / 2)
    b = rho1 / a
    nrow, nchan, ncorr = shape
    white = rng.standard_normal((nrow, nchan + 1, ncorr)) + 1j * rng.standard_normal((nrow, nchan + 1, ncorr))
    return SIGMA * (a * white[:, 1:] + b * white[:, :-1])


def test_the_factors_of_independent_channels_leave_the_estimate_alone():
    assert noise_factors([0.0, 0.0, 0.0], 64) == (6.0, 1.0)
    kappa, inflation = noise_factors([0.5, 0.0, 0.0], 64)
    assert kappa == pytest.approx(2.0) and inflation == pytest.approx(1 + 2 * 0.5 * 63 / 64)


def test_the_channel_correlation_is_measured_on_noise_and_not_on_signal():
    rng = np.random.default_rng(1)
    noise = correlated_noise(rng, (NROW, NCHAN, NCORR))
    rho = lag_correlation(noise, np.zeros(noise.shape, bool))
    assert np.nanmedian(rho[..., 0]) == pytest.approx(0.5, abs=0.03)
    assert np.nanmedian(rho[..., 1]) == pytest.approx(0.0, abs=0.03)
    bright = noise + 3.0                                  # SNR 30 per channel: not noise-like, left out
    assert np.isnan(lag_correlation(bright, np.zeros(noise.shape, bool))).all()


@pytest.mark.parametrize("delay_turns", [0.0, 0.5, 1.0])
def test_a_bright_source_with_a_residual_delay_gets_the_weight_of_its_noise(delay_turns):
    """The weight of every channel is the one whose sum gives the true noise of the subband average, whatever phase
    slope a residual delay (up to a turn per subband here) puts across the band. The classic scatter takes the
    slope for noise and the channels as independent."""
    rng = np.random.default_rng(2)
    noise = correlated_noise(rng, (NROW, NCHAN, NCORR))
    slope = np.exp(2j * np.pi * delay_turns * np.arange(NCHAN) / NCHAN)
    data = 2.0 * slope[None, :, None] + noise            # SNR 20 per channel
    flags = np.zeros(data.shape, bool)
    _, inflation = noise_factors([0.5, 0.0, 0.0], NCHAN)
    weight, starved = row_weights(data, flags, 2, rho=[0.5, 0.0, 0.0], inflation=inflation)
    truth = np.mean(np.abs(noise.mean(axis=1)) ** 2) / 2  # per-part variance of the subband average
    assert not starved.any()
    assert np.median(weight) * NCHAN * truth == pytest.approx(1.0, rel=0.05)
    classic, _ = row_weights(data, flags, 2, estimator="classic")
    ratio = np.median(classic) * NCHAN * truth
    assert ratio > 1.8 if delay_turns == 0 else ratio < 0.05


def test_an_rfi_spike_does_not_lower_the_weight_of_its_row():
    rng = np.random.default_rng(3)
    data = correlated_noise(rng, (200, NCHAN, NCORR), rho1=0.0)
    spiked = data.copy()
    spiked[:, 30] += 50.0
    flags = np.zeros(data.shape, bool)
    clean, _ = row_weights(data, flags, 2)
    hit, _ = row_weights(spiked, flags, 2)
    assert np.median(hit / clean) == pytest.approx(1.0, abs=0.05)


def test_rows_with_too_few_channels_are_starved_and_short_ones_fall_back_to_the_scatter():
    rng = np.random.default_rng(4)
    data = correlated_noise(rng, (50, NCHAN, NCORR), rho1=0.0)
    flags = np.ones(data.shape, bool)
    flags[:, ::4] = False                                  # no three neighbours unflagged: classic scatter
    weight, starved = row_weights(data, flags, 2)
    assert not starved.any() and np.median(weight) == pytest.approx(1 / SIGMA ** 2, rel=0.15)
    flags[:, :] = True
    flags[:, 0] = False
    weight, starved = row_weights(data, flags, 2)
    assert starved.all() and not weight.any()
    with pytest.raises(ValueError):
        row_weights(data, flags, 2, estimator="robust")
