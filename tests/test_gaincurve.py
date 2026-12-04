"""The native gain-curve table (``gencal caltype='gc'``) against CASA's arithmetic and CASA's table for RSM07."""
import shutil
from pathlib import Path

import numpy as np
import pytest

from vlbipy.casacore_format.table import Table
from vlbipy.solvers.gaincurve import NCOEF, el_to_za_matrix, gain_curve_parameters, gaincurve

RSM07 = Path(__file__).resolve().parents[1] / "test" / "RSM07"


def test_elevation_polynomial_is_re_expanded_in_zenith_angle():
    coefficients = np.zeros(NCOEF)
    coefficients[:3] = [0.85, 5.0e-3, -5.5e-5]                     # a typical ANTAB POLY(el), peak near 45 deg
    za = np.linspace(0.0, 80.0, 9)
    expanded = el_to_za_matrix()[:NCOEF, :NCOEF].astype(float) @ coefficients
    assert np.allclose(np.polyval(expanded[::-1], za), np.polyval(coefficients[::-1], 90.0 - za), atol=1e-6)


def test_power_curve_is_scaled_by_dpfu_and_a_voltage_curve_squares_only_its_first_polarization():
    gain = np.zeros((3, 2), dtype=np.float32)
    gain[:, 0] = [1.0, 0.5, 0.0]
    gain[:, 1] = [2.0, 0.0, 0.0]
    dpfu = np.array([0.1, 0.2], dtype=np.float32)
    power = gain_curve_parameters(["POWER(ZA)"], np.array([3]), [gain], [dpfu])[0]
    assert np.allclose(power[:3], [0.1, 0.05, 0.0]) and np.allclose(power[NCOEF:NCOEF + 3], [0.4, 0.0, 0.0])
    voltage = gain_curve_parameters(["VOLTAGE(ZA)"], np.array([3]), [gain], [dpfu])[0]
    assert np.allclose(voltage[:3], 0.1 * np.array([1.0, 1.0, 0.25]))      # (1 + 0.5 za)^2
    assert np.all(voltage[NCOEF:] == 0.0)                                   # CASA's quirk, kept on purpose


@pytest.mark.skipif(not (RSM07 / "RSM07.mms").is_dir() or not (RSM07 / "caltables" / "RSM07.gcal").is_dir(),
                    reason="RSM07 test data not available")
def test_rsm07_gain_curve_table_is_identical_to_casa(tmp_path):
    native = tmp_path / "RSM07.gcal"
    report = gaincurve(RSM07 / "RSM07.mms", native, caltype="gc")
    assert report["rows"] == 48
    with Table(RSM07 / "caltables" / "RSM07.gcal") as casa, Table(native) as ours:
        assert ours.colnames() == casa.colnames() and ours.nrows() == casa.nrows()
        for column in casa.colnames():
            if column == "WEIGHT":                                          # undefined in both
                continue
            assert np.array_equal(np.asarray(ours.getcol(column)), np.asarray(casa.getcol(column))), column
        assert ours.info() == casa.info()
        assert sorted(ours.getkeywords()) == sorted(casa.getkeywords())
        for name in ("OBSERVATION", "ANTENNA", "FIELD", "SPECTRAL_WINDOW"):
            with Table(native / name) as sub_ours, Table(RSM07 / "caltables" / "RSM07.gcal" / name) as sub_casa:
                assert sub_ours.colnames() == sub_casa.colnames(), name
                for column in sub_casa.colnames():
                    left, right = sub_ours.getcol(column), sub_casa.getcol(column)
                    assert (left == right if isinstance(right, list) else np.array_equal(left, right)), (name, column)


# -- polynomials longer than CASA's 8 coefficients --

#: A nine-term ANTAB POLY (elevation, power) whose ninth term matters: cut to eight it is ~20x off at 60 deg.
NINE_TERMS = np.array([-0.396588307618, 0.319842329619, -0.0305994179281, 0.00155527421339, -4.6141588862e-05,
                       8.26673512293e-07, -8.82266489915e-09, 5.17279119815e-11, -1.28519741343e-13])
ELEVATIONS = np.linspace(10.0, 85.0, 300)


def _zenith_curve(params, ncoef, pol=0):
    """Evaluate one polarization of an FPARAM vector at ELEVATIONS (in zenith angle, as the application does)."""
    return np.polynomial.polynomial.polyval(90.0 - ELEVATIONS, params[pol * ncoef:(pol + 1) * ncoef].astype(float))


def test_a_nine_term_elevation_curve_is_kept_whole_with_ncoef_nine():
    gain = np.repeat(NINE_TERMS.astype(np.float32)[:, None], 2, axis=1)
    dpfu = np.array([0.1, 0.2], dtype=np.float32)
    original = np.polynomial.polynomial.polyval(ELEVATIONS, NINE_TERMS)
    whole = gain_curve_parameters(["POWER(EL)"], np.array([9]), [gain], [dpfu], ncoef=9)[0]
    assert whole.shape == (18,) and whole.dtype == np.float32
    for pol in range(2):
        assert np.allclose(_zenith_curve(whole, 9, pol) / dpfu[pol], original, rtol=2e-4)
    cut = gain_curve_parameters(["POWER(EL)"], np.array([9]), [gain], [dpfu])[0]          # CASA: 8 terms
    assert np.max(np.abs(_zenith_curve(cut, NCOEF) / 0.1 / original - 1.0)) > 1.0


def _write_gain_curve_ms(tmp_path: Path, rows: list[tuple]) -> Path:
    """test_accor's synthetic MS (4 antennas, 2 subbands) with a GAIN_CURVE subtable of ``rows``:
    ``(antenna, spw, type, coefficients)``, the same polynomial for both polarizations, DPFU 0.1 and 0.2."""
    from vlbipy.casacore_format.aipsio import TableRef
    from vlbipy.casacore_format.writer import array_column, create_table, scalar_column
    from test_accor import make_ms
    base = make_ms(tmp_path / "base.ms")
    ms = tmp_path / "gc.ms"
    names = ("ANTENNA", "FIELD", "OBSERVATION", "SPECTRAL_WINDOW", "GAIN_CURVE")
    create_table(ms, [scalar_column("TIME", "double")], 0, {}, keywords={n: TableRef(f"././{n}") for n in names})
    for name in names[:-1]:
        shutil.copytree(base / name, ms / name)
    columns = [scalar_column("ANTENNA_ID", "int"), scalar_column("FEED_ID", "int"),
               scalar_column("SPECTRAL_WINDOW_ID", "int"), scalar_column("TIME", "double"),
               scalar_column("INTERVAL", "double"), scalar_column("TYPE", "string"),
               scalar_column("NUM_POLY", "int"), array_column("GAIN", "float"),
               array_column("SENSITIVITY", "float")]
    create_table(ms / "GAIN_CURVE", columns, len(rows), {
        "ANTENNA_ID": np.array([r[0] for r in rows], np.int32), "FEED_ID": np.full(len(rows), -1, np.int32),
        "SPECTRAL_WINDOW_ID": np.array([r[1] for r in rows], np.int32), "TIME": np.full(len(rows), 5.0e9 + 100.0),
        "INTERVAL": np.full(len(rows), 200.0), "TYPE": [r[2] for r in rows],
        "NUM_POLY": np.array([len(r[3]) for r in rows], np.int32),
        "GAIN": [np.repeat(np.asarray(r[3], np.float32)[:, None], 2, axis=1) for r in rows],
        "SENSITIVITY": [np.array([0.1, 0.2], np.float32)] * len(rows)})
    return ms


def test_native_table_cuts_to_eight_like_casa_or_keeps_every_coefficient(tmp_path):
    short = [1.0, -1.0e-3, 2.0e-6]
    ms = _write_gain_curve_ms(tmp_path, [(0, spw, "POWER(EL)", NINE_TERMS) for spw in range(2)]
                              + [(1, spw, "POWER(ZA)", short) for spw in range(2)])
    casa_like = gaincurve(ms, tmp_path / "casa.gcal", caltype="gc")
    assert casa_like["coefficients"] == NCOEF and casa_like["truncated"] == 2
    report = gaincurve(ms, tmp_path / "whole.gcal", caltype="gc", max_coefficients=None)
    assert report["coefficients"] == 9 and report["truncated"] == 0 and report["rows"] == 4
    with Table(tmp_path / "whole.gcal") as table:
        fparam = np.asarray(table.getcol("FPARAM")).reshape(4, 18)
        antennas = np.asarray(table.getcol("ANTENNA1"))
    original = np.polynomial.polynomial.polyval(ELEVATIONS, NINE_TERMS)
    for row in np.flatnonzero(antennas == 0):
        assert np.allclose(_zenith_curve(fparam[row], 9, 1) / 0.2, original, rtol=2e-4)
    for row in np.flatnonzero(antennas == 1):                    # a short curve is copied as it is, zero-padded
        assert np.allclose(fparam[row, :3], 0.1 * np.array(short, np.float32), rtol=1e-6)
        assert np.all(fparam[row, 3:9] == 0.0)


def test_dask_ms_reads_the_rows_saved_before_a_casa_refit(tmp_path):
    from vlbipy.backends.dask_ms import _original_gain_curve
    original = _write_gain_curve_ms(tmp_path / "a", [(0, 0, "POWER(EL)", NINE_TERMS)])
    refitted = _write_gain_curve_ms(tmp_path / "b", [(0, 0, "POWER(ZA)", [1.0, 2.0e-3])])
    backup = tmp_path / "gc.gain_curve.original"
    shutil.copytree(original / "GAIN_CURVE", backup)
    assert _original_gain_curve(refitted, backup) == backup
    assert _original_gain_curve(original, backup) is None                       # not refitted: read the MS
    assert _original_gain_curve(refitted, tmp_path / "missing") is None
    other = _write_gain_curve_ms(tmp_path / "c", [(1, 0, "POWER(ZA)", [1.0, 2.0e-3])])
    assert _original_gain_curve(other, backup) is None                          # another import: stale backup


def test_dask_ms_backend_writes_every_coefficient_and_falls_back_to_the_casa_refit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vlbipy.backends.casa import CasaCalibrationOps
    from vlbipy.backends.dask_ms import DaskMsCalibrationOps
    ms = _write_gain_curve_ms(tmp_path, [(0, 0, "POWER(EL)", NINE_TERMS)])
    ops = object.__new__(DaskMsCalibrationOps)
    ops._backend = SimpleNamespace(caldir=lambda: tmp_path)
    casa_path = []
    monkeypatch.setattr(CasaCalibrationOps, "_run_gain_curve_task",
                        lambda self, code, params, metadata=None: casa_path.append(params["caltable"]))
    params = {"vis": str(ms), "caltable": str(tmp_path / "gc.gcal"), "caltype": "gc"}
    ops._run_gain_curve_task("gc", params)
    with Table(tmp_path / "gc.gcal") as table:
        assert np.asarray(table.getcol("FPARAM")).size == 18
    assert not casa_path
    ops._run_gain_curve_task("gc", dict(params, antenna="EF"))                 # a selection: CASA (and its refit)
    assert casa_path == [params["caltable"]]
