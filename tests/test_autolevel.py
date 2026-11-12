"""The autocorrelation level correction and the Tsys levelling across subbands (``vlbipy.solvers.autolevel``)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vlbipy.casacore_format.table import Table
from vlbipy.solvers.autolevel import autolevel, clean_fraction, level_gains, level_tsys_subbands

casatools = pytest.importorskip("casatools")

from test_accor import DT, NANT, NCHAN, NSPW, T0, make_ms  # noqa: E402


def _bandpass(nchan: int) -> np.ndarray:
    """A smooth bandpass shape normalised to mean 1, as the correlator delivers an autocorrelation."""
    shape = np.sin(np.linspace(0.15, np.pi - 0.15, nchan)) ** 0.5
    return shape / shape.mean()


def test_clean_fraction_falls_by_the_power_share_of_the_interference():
    nchan = 64
    clean = _bandpass(nchan)
    rfi = clean.copy()
    rfi[30] += 0.25 * nchan                      # a line carrying 25% extra power
    rfi /= rfi.mean()                            # renormalised by the correlator
    spectrum = np.stack([clean, rfi])[:, :, None]
    ratio = clean_fraction(spectrum, 6)[:, 0]
    assert ratio[1] / ratio[0] == pytest.approx(1 / 1.25, rel=1e-6)
    assert np.isnan(clean_fraction(np.zeros((1, nchan, 1)), 6)[0, 0])


def test_level_gains_are_relative_to_the_interference_free_level_and_one_without_data():
    ratio = np.array([[1.2, 1.2], [1.2, np.nan], [0.6, 1.2], [1.2, 1.2], [1.2, 1.2], [0.03, 1.2]])
    antenna = np.zeros(6, dtype=int)
    spw = np.zeros(6, dtype=int)
    gains, summary = level_gains(ratio, antenna, spw, percentile=90.0, min_gain=0.3)
    assert gains[0, 0] == pytest.approx(1.0)
    assert gains[2, 0] == pytest.approx(np.sqrt(0.5))
    assert gains[5, 0] == pytest.approx(0.3)                  # clipped
    assert gains[1, 1] == 1.0                                  # no measurement
    assert summary[(0, 0, 0)]["clipped"] == 1
    assert summary[(0, 0, 0)]["below_20"] == pytest.approx(2 / 6)


def test_autolevel_table_corrects_the_bins_with_interference_and_covers_every_antenna(tmp_path):
    ms = make_ms(tmp_path / "sim.ms", flag_ll_antenna1_scan1=False)
    with Table(ms, readonly=False) as table:
        data = np.asarray(table.getcol("DATA"))
        a1, a2 = np.asarray(table.getcol("ANTENNA1")), np.asarray(table.getcol("ANTENNA2"))
        scan, ddid = np.asarray(table.getcol("SCAN_NUMBER")), np.asarray(table.getcol("DATA_DESC_ID"))
        time = np.asarray(table.getcol("TIME"))
        auto = a1 == a2
        shape = _bandpass(NCHAN)
        for row in np.flatnonzero(auto):
            for corr in (0, 3):
                data[row, :, corr] = shape * data[row, :, corr].real.mean()
        # Antenna 1, subband 0, scan 1, its first three integrations: a line doubling the power (RR only).
        hit = auto & (a1 == 1) & (ddid == 0) & (scan == 1) & (time < T0 + 3 * DT)
        for row in np.flatnonzero(hit):
            spectrum = shape.copy()
            spectrum[NCHAN // 2] += NCHAN
            data[row, :, 0] = spectrum / spectrum.mean() * data[row, :, 0].real.mean()
        table.putcol("DATA", data)
    caltable = tmp_path / "sim.autolevel"
    report = autolevel(ms, caltable, solint=1.0, edge_fraction=0.125, workers=1)
    tb = casatools.table()
    tb.open(str(caltable))
    try:
        gains = np.abs(tb.getcol("CPARAM"))[:, 0, :]        # (npol, nrow)
        flags = tb.getcol("FLAG")
        ant, spws, times = tb.getcol("ANTENNA1"), tb.getcol("SPECTRAL_WINDOW_ID"), tb.getcol("TIME")
        assert tb.getkeyword("VisCal") == "G Jones"
    finally:
        tb.close()
    assert not flags.any()
    # Every antenna and subband has rows, the one without data (antenna 3) at gain 1.
    assert {(a, s) for a in range(NANT) for s in range(NSPW)} <= set(zip(ant.tolist(), spws.tolist()))
    assert np.all(gains[:, ant == 3] == 1.0)
    rows = (ant == 1) & (spws == 0) & (times < T0 + 3 * DT)
    assert rows.sum() == 3
    assert np.allclose(gains[0, rows], np.sqrt(0.5), rtol=1e-3)
    assert np.allclose(gains[1, rows], 1.0)
    assert np.allclose(gains[:, ~rows], 1.0)
    assert report["summary"][("A1", 0, 0)]["below_20"] > 0


def test_tsys_levelling_keeps_the_common_behaviour_and_drops_one_subband_excursions(tmp_path):
    from vlbipy.solvers.caltable import write_jones_table
    ms = make_ms(tmp_path / "sim.ms")
    ntime, nspw = 20, 4
    common = np.linspace(1.0, 1.5, ntime)                       # elevation: every subband alike
    levels = np.array([30.0, 40.0, 50.0, 60.0])
    times, spws, ants, values = [], [], [], []
    for antenna in (0, 1):
        for step in range(ntime):
            for s in range(nspw if antenna == 0 else 2):           # antenna 1: two subbands only
                tsys = levels[s] * common[step]
                if antenna == 0 and s == 1 and 5 <= step < 8:
                    tsys *= 10.0                                  # a subband-only excursion the data do not see
                times.append(T0 + 10.0 * step)
                spws.append(s)
                ants.append(antenna)
                values.append([tsys, tsys * 1.1])
    nrow = len(times)
    fparam = np.asarray(values, dtype=np.float32)[:, None, :]
    flag = np.zeros(fparam.shape, dtype=bool)
    flag[3, 0, 1] = True
    table = tmp_path / "sim.tsys"
    write_jones_table(table, ms, viscal="B TSYS", times=times, field_ids=np.zeros(nrow, int), spw_ids=spws,
                      antenna_ids=ants, scan_numbers=np.ones(nrow, int), fparam=fparam, flag=flag,
                      snr=np.ones(fparam.shape))
    before = fparam.copy()
    result = level_tsys_subbands(table)
    with Table(table) as handle:
        after = np.asarray(handle.getcol("FPARAM"))
    expected = np.array([levels[s] * common[(t - T0) / 10.0 == np.arange(ntime)][0]
                         for t, s in zip(times, spws)])
    first = np.asarray(ants) == 0
    assert np.allclose(after[first, 0, 0], expected[first], rtol=1e-5)
    assert np.allclose(after[first, 0, 1][~flag[first, 0, 1]], 1.1 * expected[first][~flag[first, 0, 1]], rtol=1e-5)
    assert after[3, 0, 1] == before[3, 0, 1]                        # flagged: untouched
    assert np.array_equal(after[~first], before[~first])            # fewer than three subbands: untouched
    assert result["excursions"][("A0", 1, 0)] == pytest.approx(10.0, rel=1e-4)
    assert set(result["excursions"]) == {("A0", 1, 0), ("A0", 1, 1)}
