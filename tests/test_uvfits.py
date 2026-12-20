"""The native UVFITS writer (``exportuvfits``) against CASA's file for an RSM07 split measurement set."""
from pathlib import Path

import numpy as np
import pytest

SPLIT = Path(__file__).resolve().parents[1] / "test" / "e2e_daskms" / "calibrated_data" / "RSM07_3C345.ms"
#: AIPS AN keywords casacore takes from its own IERS tables (the native writer uses astropy's).
EARTH_ORIENTATION = ("GSTIA0", "DEGPDY", "POLARX", "POLARY", "UT1UTC", "IATUTC")


def test_icrs_header_preserves_frame_and_legacy_epoch():
    """ICRS is not FK5: keep its name alongside the legacy UVFITS J2000 epoch."""
    from types import SimpleNamespace
    from astropy.io import fits
    from vlbipy.solvers.uvfits import _primary_cards

    main = {"TIME": np.array([5e9])}
    sub = {"phase_dir": np.deg2rad([211.31, -61.307]), "direction_ref": "ICRS", "field_name": "TARGET",
           "observation": {"TELESCOPE_NAME": ["LBA"], "OBSERVER": ["TEST"]}, "rest_freq": 0.0}
    setup = {"nif": 1, "numchan": 1, "numcorr": 2, "crval3": -1.0, "cdelt3": -1.0,
             "ref_freq": 8.4e9, "bw0": 32e6, "ref_pix": 1, "meas_freq": 5}
    table = SimpleNamespace(getcolkeywords=lambda column: {})
    header = fits.Header.fromstring("".join(_primary_cards(main, sub, setup, [], [], 1, "DATA", table)))
    assert header["RADESYS"] == "ICRS"
    assert header["EPOCH"] == 2000.0
    assert "EQUINOX" not in header
    assert header["CRVAL6"] == pytest.approx(211.31)
    assert header["CRVAL7"] == pytest.approx(-61.307)


@pytest.mark.parametrize("frame", ["ICRS", "J2000", "B1950"])
def test_imported_field_metadata_survives_split(tmp_path, frame):
    """The import schema and split row reduction retain directions, frames and UTC time metadata."""
    from vlbipy.casacore_format.table import Table
    from vlbipy.solvers.idi_subtables import _write
    from vlbipy.solvers.split import _reduce_field

    directions = np.array([[[1.0, -0.5]], [[2.0, -1.0]]])
    values = {name: directions.copy() for name in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR")}
    values.update(NAME=["CAL", "TARGET"], CODE=["", ""], FLAG_ROW=np.zeros(2, dtype=bool),
                  NUM_POLY=np.zeros(2, dtype=np.int32), SOURCE_ID=np.arange(2, dtype=np.int32),
                  TIME=np.array([5e9, 5e9 + 10]))
    _write(tmp_path, "FIELD", 2, values, field_ref=frame)
    _reduce_field(tmp_path / "FIELD", 1)
    with Table(tmp_path / "FIELD") as field:
        assert field.nrows() == 1
        for name in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"):
            assert field.getcolkeywords(name)["MEASINFO"]["Ref"] == frame
            assert np.array_equal(field.getcell(name, 0), directions[1])
        assert field.getcolkeywords("TIME")["MEASINFO"]["Ref"] == "UTC"
        assert field.getcell("TIME", 0) == 5e9 + 10


@pytest.mark.parametrize("native_supported", [True, False])
def test_export_ops_prefer_native_writer(tmp_path, monkeypatch, native_supported):
    """Both real backends inherit the ICRS-aware writer, retaining CASA for unsupported layouts."""
    from unittest.mock import MagicMock
    from vlbipy.backends.casa import CasaExportOps
    from vlbipy.solvers import uvfits

    native = MagicMock(side_effect=None if native_supported else NotImplementedError("unsupported layout"))
    monkeypatch.setattr(uvfits, "exportuvfits", native)
    backend = MagicMock()
    ops = CasaExportOps(backend)
    target = ops.uvfits("TEST", "SRC", split_ms=str(tmp_path / "source.ms"))
    assert target == str(tmp_path / "source.uvfits")
    native.assert_called_once()
    assert backend.tasks.exportuvfits.call_count == (0 if native_supported else 1)
    if not native_supported:
        assert backend.tasks.exportuvfits.call_args == native.call_args


def test_multisource_export_is_left_to_casa(tmp_path):
    from vlbipy.solvers.uvfits import exportuvfits
    with pytest.raises(NotImplementedError):
        exportuvfits(tmp_path / "missing.ms", tmp_path / "out.uvfits", multisource=True)


@pytest.mark.skipif(not SPLIT.is_dir(), reason="RSM07 split measurement set not available")
def test_rsm07_split_exports_like_casa(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                                   # CASA drops its log in the working directory
    pytest.importorskip("casatools")
    casatasks = pytest.importorskip("casatasks")
    from astropy.io import fits
    from vlbipy.casacore_format.table import Table
    from vlbipy.solvers.uvfits import exportuvfits
    options = {"datacolumn": "data", "multisource": False, "combinespw": True, "padwithflags": True,
               "overwrite": True}
    casatasks.exportuvfits(vis=str(SPLIT), fitsfile=str(tmp_path / "casa.uvfits"), **options)
    report = exportuvfits(SPLIT, tmp_path / "native.uvfits", **options)
    assert report["groups"] > 0
    with fits.open(tmp_path / "casa.uvfits") as casa, fits.open(tmp_path / "native.uvfits") as ours:
        assert [h.name for h in ours] == [h.name for h in casa]
        header = ours[0].header.copy()
        if "RADESYS" in header:
            assert header.pop("RADESYS") == "ICRS"
            assert header["EPOCH"] == 2000.0
        assert list(header.items()) == list(casa[0].header.items())
        # Data and parameters, but for DATE: CASA writes TIME_CENTROID, half an integration after the time of the uvw.
        raw, casa_raw = ours[0].data.view(np.ndarray), casa[0].data.view(np.ndarray)
        dates = [raw.dtype.names[k] for k, name in enumerate(ours[0].data.parnames) if name.startswith("DATE")]
        for name in raw.dtype.names:
            if name not in dates:
                assert np.array_equal(raw[name], casa_raw[name]), name
        with Table(SPLIT) as table:
            offset = np.unique(np.round(table.getcol("TIME_CENTROID") - table.getcol("TIME"), 6))
        late = sum(casa_raw[name].astype(float) - raw[name].astype(float) for name in dates) * 86400
        assert offset.size == 1 and np.allclose(late, offset[0], atol=0.02)        # float32 fractions of a day
        for index in range(1, len(casa)):
            assert list(ours[index].header) == list(casa[index].header)
            for card, our_card in zip(casa[index].header.cards, ours[index].header.cards):
                if card.keyword in EARTH_ORIENTATION:
                    assert our_card.value == pytest.approx(card.value, abs=2e-3), card.keyword
                else:
                    assert our_card.image == card.image, card.keyword
            for name in casa[index].data.columns.names:
                assert np.array_equal(np.asarray(ours[index].data[name]), np.asarray(casa[index].data[name])), name


def _main_with_jittered_centroids(nif=4, times=(100.0, 110.0), baselines=((0, 1), (0, 2), (1, 2)), seed=1):
    """Rows of a time-averaged split: TIME is the bin centre in every IF, TIME_CENTROID moves per IF (weights)."""
    from vlbipy.solvers.uvfits import _integration_times
    rng = np.random.default_rng(seed)
    rows = [(t, a1, a2, spw) for t in times for a1, a2 in baselines for spw in range(nif)]
    rng.shuffle(rows)
    time, ant1, ant2, spw = (np.array(col) for col in zip(*rows))
    main = {"TIME": time.astype(float), "TIME_CENTROID": time + rng.uniform(-1.5, 1.5, time.size),
            "INTERVAL": np.full(time.size, 10.0), "ANTENNA1": ant1, "ANTENNA2": ant2, "DATA_DESC_ID": spw,
            "FIELD_ID": np.zeros(time.size, int), "ARRAY_ID": np.zeros(time.size, int)}
    return main | {"DATE": _integration_times(main)}, spw


def test_combinespw_groups_never_mix_baselines():
    """V589 (2026-12-02): casacore groups on TIME_CENTROID, which differs per spectral window after averaging, and
    copied other baselines' rows into the IFs of a group (26-28 % of the samples). Each group must hold the rows
    of one baseline and one integration, every IF once."""
    from vlbipy.solvers.uvfits import _output_rows, _sorted_rows
    main, if_of_row = _main_with_jittered_centroids()
    index, first, ngroups = _output_rows(main, _sorted_rows(main, True), if_of_row, 4, True, True)
    assert ngroups == index.shape[0] == 6 and not np.any(index < 0)
    for out_row, lead in zip(index, first):
        assert np.all(if_of_row[out_row] == np.arange(4))
        for name in ("ANTENNA1", "ANTENNA2", "TIME"):
            assert np.unique(main[name][out_row]).size == 1, name
        assert lead == out_row[0]
    assert np.all(np.diff(main["DATE"][first]) >= 0) and first.size == 6        # time-baseline order
    assert sorted(index.ravel().tolist()) == list(range(main["TIME"].size))     # every row exactly once


def test_combinespw_pads_a_missing_if_and_splits_a_repeated_one():
    from vlbipy.solvers.uvfits import UvfitsExportError, _output_rows, _sorted_rows
    main, if_of_row = _main_with_jittered_centroids(times=(100.0,), baselines=((0, 1),))
    keep = if_of_row != 2                                         # IF 2 flagged out of the split
    sub = {k: v[keep] for k, v in main.items()}
    index, first, ngroups = _output_rows(sub, _sorted_rows(sub, True), if_of_row[keep], 4, True, True)
    assert ngroups == 1 and index[0, 2] == -1 and np.all(index[0, [0, 1, 3]] >= 0)
    with pytest.raises(UvfitsExportError):
        _output_rows(sub, _sorted_rows(sub, True), if_of_row[keep], 4, True, False)
    twice = {k: np.concatenate([v, v[if_of_row == 1]]) for k, v in main.items()}
    ifs = np.concatenate([if_of_row, [1]])
    index, _, ngroups = _output_rows(twice, _sorted_rows(twice, True), ifs, 4, True, True)
    assert ngroups == 2 and sorted(index[index >= 0].tolist()) == list(range(ifs.size))


def _rows(rows, array=None):
    """Main-table columns of ``(TIME, INTERVAL, ANTENNA1, ANTENNA2, DATA_DESC_ID)`` rows."""
    time, interval, ant1, ant2, ddid = (np.array(column) for column in zip(*rows))
    return {"TIME": 5e9 + time.astype(float), "INTERVAL": interval.astype(float), "ANTENNA1": ant1, "ANTENNA2": ant2,
            "DATA_DESC_ID": ddid, "ARRAY_ID": np.zeros(time.size, int) if array is None else np.array(array)}


def test_every_row_of_a_bin_gets_the_middle_of_the_bin():
    """ES116A (2026-12-20): with a date per baseline Difmap found 20617 integrations instead of 2214 in one file and
    its self-calibration flagged 3/4 of the data. Rows that miss a part of the bin must get the date of the bin."""
    from vlbipy.solvers.uvfits import _integration_times
    # Bins 0-10 and 10-20 s; then a scan that starts at 33 s and whose last bin has 6 s.
    rows = [(5, 10, 0, 1, 0), (5, 10, 0, 1, 1), (2, 4, 0, 2, 0), (3, 6, 0, 2, 1), (9, 2, 1, 2, 0),
            (15, 10, 0, 1, 0), (11, 2, 0, 2, 0), (19, 2, 1, 2, 0),
            (38, 10, 0, 1, 0), (46, 6, 0, 1, 0), (44, 2, 0, 2, 0)]
    expected = [5, 5, 5, 5, 5, 15, 15, 15, 38, 46, 46]
    shuffle = np.random.default_rng(3).permutation(len(rows))
    dates = _integration_times(_rows([rows[k] for k in shuffle])) - 5e9
    assert np.allclose(dates, np.array(expected)[shuffle], atol=1e-6)
    assert np.unique(dates).size == 4                                     # equal to the last bit inside a bin


def test_dates_of_data_without_averaging_are_the_times():
    from vlbipy.solvers.uvfits import _integration_times
    rows = [(2 * k, 2, a, b, spw) for k in range(5) for a, b in ((0, 1), (0, 2), (1, 2)) for spw in range(2)]
    main = _rows(rows)
    assert np.allclose(_integration_times(main), main["TIME"], rtol=0, atol=1e-6)


def test_rows_of_one_baseline_never_share_a_date():
    """Two baselines with other integration times: the 8-s row covers four 2-s rows, which stay apart."""
    from vlbipy.solvers.uvfits import _integration_times
    rows = [(4, 8, 0, 1, 0)] + [(1 + 2 * k, 2, 2, 3, 0) for k in range(4)] + [(9, 2, 0, 1, 0), (9, 2, 2, 3, 0)]
    main = _rows(rows)
    assert np.allclose(_integration_times(main), main["TIME"], rtol=0, atol=1e-6)
    # As arrays of their own, each is regular: no row of one changes the dates of the other.
    main = _rows([(4, 8, 0, 1, 0), (1, 2, 2, 3, 0), (3, 2, 2, 3, 0), (3, 2, 2, 4, 0)], array=[0, 1, 1, 1])
    assert np.allclose(_integration_times(main) - 5e9, [4, 1, 3, 3], atol=1e-6)
