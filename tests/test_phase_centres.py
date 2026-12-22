"""Several phase centres (:mod:`vlbipy.solvers.phase_centres`): two correlator passes of one synthetic recording, from
the FITS-IDI files to the calibrated splits."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vlbipy.casacore_format.table import Table
from vlbipy.solvers import corrected
from vlbipy.solvers.caltable import write_jones_table
from vlbipy.solvers.flagmanager import save_version
from vlbipy.solvers.idi_import import import_fitsidi
from vlbipy.solvers.msio import ms_parts, read_setup
from vlbipy.solvers.ms_metadata import ms_summary
from vlbipy.solvers.phase_centres import (RECORD_FILENAME, describe_sets, divide_rows, follow_reference, load_record,
                                          pass_names, reference_signature, separate_passes, simultaneous_sources)
from vlbipy.solvers.split import split

ANTENNAS = ["EF", "WB", "ME"]
SOURCES = ["CAL", "TGT", "SIDE"]
NBAND, NCHAN, INTTIM, JD0 = 2, 4, 2.0, 2460737.5
SCANS = [("CAL", 0.0), ("ON", 100.0), ("CAL", 200.0), ("ON", 300.0)]           # ON: what the pass points at
NTIME = 10


def _visibility(source: str, rows: int) -> np.ndarray:
    """Per source: an amplitude and a phase; the same samples in every pass."""
    level = {"CAL": 2.0, "TGT": 0.5 * np.exp(0.3j), "SIDE": 0.1 * np.exp(-1.0j)}[source]
    return np.full((rows, NBAND, NCHAN, 4), level, dtype=np.complex64)


def _idi(path, on: str, *, gain: float = 1.0, skip: int = 0, later: float = 0.0, freq: float = 1.6e9):
    """One pass: the calibrator scans and the ON scans at the phase centre ``on`` (the first ``skip`` integrations of
    which are missing), ``later`` seconds after those of the other passes."""
    from astropy.io import fits
    common = {"NO_STKD": 4, "STK_1": -1, "NO_BAND": NBAND, "NO_CHAN": NCHAN, "REF_FREQ": freq, "CHAN_BW": 5e5,
              "REF_PIXL": 1.0, "OBSCODE": "SYN", "TABREV": 1}

    def table(name, columns, **header):
        hdu = fits.BinTableHDU.from_columns([fits.Column(n, f, array=a, dim=d) for n, f, a, d in columns], name=name)
        for key, value in {**common, **header}.items():
            hdu.header[key] = value
        return hdu

    nant = len(ANTENNAS)
    positions = np.array([[4.03e6, 4.9e5, 4.9e6], [3.83e6, 4.4e5, 5.06e6], [5.1e6, 2.0e6, -3.2e6]])
    geometry = table("ARRAY_GEOMETRY", [("ANNAME", "8A", ANTENNAS, None), ("STABXYZ", "3D", positions, None),
                                        ("DERXYZ", "3E", np.zeros((nant, 3)), None),
                                        ("ORBPARM", "0D", np.zeros((nant, 0)), None), ("NOSTA", "1J", np.arange(1, nant + 1), None),
                                        ("MNTSTA", "1J", np.zeros(nant, int), None),
                                        ("STAXOF", "3E", np.zeros((nant, 3)), None),
                                        ("DIAMETER", "1E", np.full(nant, 25.0), None)],
                     ARRNAM="EVN", RDATE="2025-03-03", FRAME="GEOCENTRIC", ARRAYX=0.0, ARRAYY=0.0, ARRAYZ=0.0,
                     FREQ=freq, TIMSYS="UTC", EXTVER=1, NUMORB=0, GSTIA0=160.0, DEGPDY=360.9856, POLARX=0.0, POLARY=0.0,
                     UT1UTC=0.0, IATUTC=37.0)
    nsrc = len(SOURCES)
    zeros, perband = np.zeros(nsrc), np.zeros((nsrc, NBAND))
    source = table("SOURCE", [("SOURCE_ID", "1J", np.arange(1, nsrc + 1), None), ("SOURCE", "16A", SOURCES, None),
                              ("QUAL", "1J", np.zeros(nsrc, int), None), ("CALCODE", "4A", [""] * nsrc, None),
                              ("FREQID", "1J", np.ones(nsrc, int), None),
                              *((c, f"{NBAND}E", perband, None) for c in ("IFLUX", "QFLUX", "UFLUX", "VFLUX", "ALPHA",
                                                                         "FREQOFF")),
                              ("RAEPO", "1D", np.array([150.0, 157.0, 157.01]), None),
                              ("DECEPO", "1D", np.array([25.0, 26.0, 26.0]), None),
                              ("EQUINOX", "8A", ["J2000"] * nsrc, None), ("RAAPP", "1D", zeros, None),
                              ("DECAPP", "1D", zeros, None), ("SYSVEL", f"{NBAND}D", perband, None),
                              ("VELTYP", "8A", ["GEOCENTR"] * nsrc, None), ("VELDEF", "8A", ["RADIO"] * nsrc, None),
                              ("RESTFREQ", f"{NBAND}D", perband, None), ("PMRA", "1D", zeros, None),
                              ("PMDEC", "1D", zeros, None), ("PARALLAX", "1E", zeros, None)])
    frequency = table("FREQUENCY", [("FREQID", "1J", np.array([1]), None),
                                    ("BANDFREQ", f"{NBAND}D", np.array([[0.0, 2e6]]), None),
                                    ("CH_WIDTH", f"{NBAND}E", np.full((1, NBAND), 5e5), None),
                                    ("TOTAL_BANDWIDTH", f"{NBAND}E", np.full((1, NBAND), 2e6), None),
                                    ("SIDEBAND", f"{NBAND}J", np.ones((1, NBAND), int), None)])
    antenna = table("ANTENNA", [("TIME", "1D", np.full(nant, 0.5), None), ("TIME_INTERVAL", "1E", np.ones(nant), None),
                                ("ANNAME", "8A", ANTENNAS, None), ("ANTENNA_NO", "1J", np.arange(1, nant + 1), None),
                                ("ARRAY", "1J", np.ones(nant, int), None), ("FREQID", "1J", np.ones(nant, int), None),
                                ("NO_LEVELS", "1J", np.full(nant, 4), None), ("POLTYA", "1A", ["R"] * nant, None),
                                ("POLAA", f"{NBAND}E", np.zeros((nant, NBAND)), None),
                                ("POLTYB", "1A", ["L"] * nant, None),
                                ("POLAB", f"{NBAND}E", np.zeros((nant, NBAND)), None)], NOPCAL=0, POLTYPE="")
    tsys = np.full((nant, NBAND), 50.0)
    temperature = table("SYSTEM_TEMPERATURE", [
        ("TIME", "1D", np.zeros(nant), None), ("TIME_INTERVAL", "1E", np.ones(nant), None),
        ("SOURCE_ID", "1J", np.ones(nant, int), None), ("ANTENNA_NO", "1J", np.arange(1, nant + 1), None),
        ("ARRAY", "1J", np.ones(nant, int), None), ("FREQID", "1J", np.ones(nant, int), None),
        ("TSYS_1", f"{NBAND}E", tsys, None), ("TANT_1", f"{NBAND}E", tsys, None),
        ("TSYS_2", f"{NBAND}E", tsys, None), ("TANT_2", f"{NBAND}E", tsys, None)], NO_POL=2)

    blocks = []
    pairs = [(i, j) for i in range(nant) for j in range(i, nant)]
    for name, start in SCANS:
        actual = on if name == "ON" else name
        steps = np.arange(skip if name == "ON" else 0, NTIME)
        count = len(steps) * len(pairs)
        times = np.repeat(start + later + INTTIM * steps, len(pairs))
        base = np.tile([256 * (i + 1) + j + 1 for i, j in pairs], len(steps))
        vis = _visibility(actual, count) * gain
        weight = np.ones(vis.shape, dtype=np.float32)
        flux = np.stack([vis.real, vis.imag, weight], axis=-1).astype(np.float32).reshape(count, -1)
        blocks.append((times, base, np.full(count, SOURCES.index(actual) + 1), flux))
    times, base, ids, flux = (np.concatenate([b[k] for b in blocks]) for k in range(4))
    n = times.size
    uv = table("UV_DATA", [("UU---SIN", "1E", base * 1e-6, None), ("VV---SIN", "1E", base * 2e-6, None),
                           ("WW---SIN", "1E", base * 3e-6, None), ("DATE", "1D", np.full(n, JD0), None),
                           ("TIME", "1D", times / 86400.0, None), ("BASELINE", "1J", base, None),
                           ("ARRAY", "1J", np.ones(n, int), None), ("SOURCE_ID", "1J", ids, None),
                           ("FREQID", "1J", np.ones(n, int), None), ("INTTIM", "1E", np.full(n, INTTIM), None),
                           ("FLUX", f"{flux.shape[1]}E", flux, None)],
               NMATRIX=1, MAXIS=6, MAXIS1=3, CTYPE1="COMPLEX", CDELT1=1.0, CRPIX1=1.0, CRVAL1=1.0,
               MAXIS2=4, CTYPE2="STOKES", CDELT2=-1.0, CRPIX2=1.0, CRVAL2=-1.0,
               MAXIS3=NCHAN, CTYPE3="FREQ", CDELT3=5e5, CRPIX3=1.0, CRVAL3=freq,
               MAXIS4=NBAND, CTYPE4="BAND", CDELT4=1.0, CRPIX4=1.0, CRVAL4=1.0,
               MAXIS5=1, CTYPE5="RA", CDELT5=0.0, CRPIX5=1.0, CRVAL5=0.0,
               MAXIS6=1, CTYPE6="DEC", CDELT6=0.0, CRPIX6=1.0, CRVAL6=0.0, TELESCOP="EVN", SORT="T*",
               OBJECT=on, EPOCH=2000.0, OBSERVER="SYN", INSTRUME="EVN", BSCALE=1.0, BZERO=0.0, BUNIT="UNCALIB",
               **{"DATE-OBS": "2025-03-03"}, **{f"CROTA{k}": 0.0 for k in range(1, 7)})
    primary = fits.PrimaryHDU()
    primary.header["GROUPS"], primary.header["GCOUNT"], primary.header["PCOUNT"] = True, 0, 0
    primary.header["ORIGIN"], primary.header["CORRELAT"], primary.header["FXCORVER"] = "SYN", "SFXC", "1"
    fits.HDUList([primary, geometry, source, frequency, antenna, temperature, uv]).writeto(path)
    return str(path)


@pytest.fixture()
def passes(tmp_path):
    return [_idi(tmp_path / "syn_1_1.IDI1", "TGT"), _idi(tmp_path / "syn_2_1.IDI1", "SIDE", skip=1)]


def _column(ms, name):
    """A main-table column of every part, with the rows in (subband, time, baseline) order."""
    blocks, keys = [], []
    for part in ms_parts(ms):
        with Table(part) as t:
            blocks.append(np.asarray(t.getcol(name)))
            keys.append(np.stack([t.getcol("DATA_DESC_ID"), np.round(np.asarray(t.getcol("TIME")), 1),
                                  t.getcol("ANTENNA1"), t.getcol("ANTENNA2")]))
    order = np.lexsort(np.concatenate(keys, axis=1)[::-1])
    return np.concatenate(blocks)[order]


def _sources(ms):
    names = read_setup(ms)["field_names"]
    return {names[i] for i in np.unique(_column(ms, "FIELD_ID"))}


def test_each_visibility_is_imported_once_and_each_phase_centre_has_its_own_set(passes, tmp_path):
    mms = tmp_path / "syn.mms"
    report = import_fitsidi(passes, mms, nparts=2, workers=1)
    per_scan = 6 * NBAND                                                     # 3 baselines + 3 autocorrelations
    assert report["rows"] == 4 * NTIME * per_scan and report["repeated"] == 2 * NTIME * per_scan
    assert _sources(mms) == {"CAL", "TGT"} and _sources(tmp_path / "syn_target_SIDE.mms") == {"SIDE"}
    keys = np.stack([_column(mms, c) for c in ("DATA_DESC_ID", "TIME", "ANTENNA1", "ANTENNA2")], axis=1)
    assert len(np.unique(keys, axis=0)) == len(keys)
    record = load_record(tmp_path)
    assert list(record) == ["SIDE"] and record["SIDE"]["ms"] == "syn_target_SIDE.mms" and record["SIDE"]["reference"] == "TGT"
    assert record["SIDE"]["separation_arcsec"] == pytest.approx(36.0 * np.cos(np.radians(26.0)), rel=1e-3)
    np.testing.assert_allclose(_column(tmp_path / "syn_target_SIDE.mms", "DATA"), np.conj(0.1 * np.exp(-1.0j)), rtol=1e-6)
    # Every pass carries the Tsys of the whole experiment.
    with Table(ms_parts(mms)[0] + "/SYSCAL") as t:
        assert t.nrows() == len(ANTENNAS) * NBAND
    assert ms_summary(mms) and ms_summary(tmp_path / "syn_target_SIDE.mms")           # both can be read as data sets


def test_one_pass_is_imported_as_before(passes, tmp_path):
    (tmp_path / RECORD_FILENAME).write_text(json.dumps({"OLD": {}}))
    report = import_fitsidi(passes[:1], tmp_path / "syn.mms", nparts=2, workers=1)
    assert report["phase_centres"] == {} and report["repeated"] == 0 and load_record(tmp_path) == {}
    assert report["rows"] == 4 * NTIME * 6 * NBAND


def test_the_declared_target_stays_in_the_main_set_and_so_does_a_declared_calibrator(passes, tmp_path):
    report = import_fitsidi(passes, tmp_path / "syn.mms", nparts=2, workers=1, prefer=["SIDE"])
    assert {n: c["reference"] for n, c in report["phase_centres"].items()} == {"TGT": "SIDE"}
    assert _sources(tmp_path / "syn.mms") == {"CAL", "SIDE"}
    report = import_fitsidi(passes, tmp_path / "in_beam.mms", nparts=2, workers=1, keep=["SIDE"])
    assert report["phase_centres"] == {} and _sources(tmp_path / "in_beam.mms") == {"CAL", "TGT", "SIDE"}
    assert report["repeated"] == 2 * NTIME * 6 * NBAND                       # the calibrator is there once all the same


def test_passes_with_other_values_are_reported(tmp_path, recwarn):
    from vlbipy.logging_utils import warnings
    said = []
    keep, warnings.anomaly = warnings.anomaly, lambda text, *a, **k: said.append(text)
    try:
        files = [_idi(tmp_path / "gate_1_1.IDI1", "TGT"), _idi(tmp_path / "gate_2_1.IDI1", "TGT", gain=3.0)]
        report = import_fitsidi(files, tmp_path / "gate.mms", nparts=2, workers=1)
    finally:
        warnings.anomaly = keep
    assert report["rows"] == report["repeated"] and "gate_2_1.IDI1" in said[0]


def test_a_source_that_seldom_overlaps_stays(tmp_path):
    n = 100
    index = {"time": np.r_[np.arange(n), np.arange(90, 190)] * 2.0, "ant1": np.zeros(2 * n, int),
             "ant2": np.ones(2 * n, int), "freqid": np.zeros(2 * n, int), "array": np.zeros(2 * n, int),
             "field": np.repeat([0, 1], n)}
    division = divide_rows(index, np.repeat([0, 1], n), ["A", "B"])
    assert division["centres"] == {} and division["main"].size == 2 * n
    assert pass_names(["/x/es1_1_1.IDI1", "es1_1_1.IDI12", "es1_2_1.idi"]) == ["es1_1_1", "es1_1_1", "es1_2_1"]


def _gain_table(path, ms, factor):
    """A G table solved on CAL: every antenna ``factor``, the last one twice that."""
    setup = read_setup(ms)
    nant, nspw = len(setup["antenna_names"]), len(setup["chan_freq"])
    time = _column(ms, "TIME")[0]
    n = nant * nspw
    gain = np.full((n, 1, 2), factor, dtype=np.complex64)
    ant, spw = np.tile(np.arange(nant), nspw), np.repeat(np.arange(nspw), nant)
    gain[ant == nant - 1] *= 2.0
    write_jones_table(path, ms, viscal="G Jones", times=np.full(n, time), field_ids=np.zeros(n, int), spw_ids=spw,
                      antenna_ids=ant, scan_numbers=np.ones(n, int), cparam=gain, flag=np.zeros(gain.shape, bool),
                      snr=np.full(gain.shape, 50.0), refant_ids=np.zeros(n, int),
                      spw_chan_freq=np.mean(setup["chan_freq"], axis=1), spw_chan_width=np.full(nspw, 2e6))
    return path


def test_a_phase_centre_takes_the_flags_weights_and_calibration_of_the_target(passes, tmp_path):
    mms, side = tmp_path / "syn.mms", tmp_path / "syn_target_SIDE.mms"
    import_fitsidi(passes, mms, nparts=2, workers=1)
    save_version(side, "as_imported")
    names = read_setup(mms)["field_names"]
    table = _gain_table(tmp_path / "cal.G", mms, 2.0)
    entries = [{"path": str(table), "interp": "nearest", "spwmap": [], "gainfield": [names.index("CAL")], "calwt": True}]
    corrected.record_deferred(mms, {names.index("TGT"): entries}, parang=False, write_flags=True)

    def edit(part, channel, weight):
        with Table(part, readonly=False) as t:
            mine = (np.asarray(t.getcol("FIELD_ID")) == names.index("TGT")) & (np.asarray(t.getcol("ANTENNA1")) == 0)
            flag = np.array(t.getcol("FLAG"), dtype=bool)
            flag[mine, channel] = True
            t.putcol("FLAG", flag)
            sigma, spectrum = np.array(t.getcol("SIGMA")), np.array(t.getcol("SIGMA_SPECTRUM"))
            sigma[mine], spectrum[mine] = weight, weight
            t.putcol("SIGMA", sigma)
            t.putcol("SIGMA_SPECTRUM", spectrum)

    def same_state():
        first = np.round(_column(mms, "TIME") - _column(mms, "TIME").min(), 1)
        target = _column(mms, "FIELD_ID") == names.index("TGT")
        present = target & ~np.isin(first, [s for n, s in SCANS if n == "ON"])          # SIDE lacks one integration
        for column in ("FLAG", "SIGMA", "SIGMA_SPECTRUM", "TIME", "ANTENNA1", "ANTENNA2"):
            np.testing.assert_array_equal(_column(side, column), _column(mms, column)[present], err_msg=column)

    for part in ms_parts(mms):
        edit(part, 1, 3.0)
    stats = follow_reference(side, mms, "SIDE", "TGT", flag_version="as_imported", workers=1)
    assert stats["unmatched"] == 0 and stats["tables"] == ["cal.G"]
    same_state()
    before = reference_signature(mms, "TGT", None)

    # Again after the target lost other channels: the flags do not pile up.
    for part in ms_parts(mms):
        with Table(part, readonly=False) as t:
            t.putcol("FLAG", np.zeros_like(np.asarray(t.getcol("FLAG"), dtype=bool)))
        edit(part, 2, 4.0)
    follow_reference(side, mms, "SIDE", "TGT", flag_version="as_imported", workers=1)
    same_state()

    split(mms, tmp_path / "tgt.ms", "TGT", chanbin=2, workers=1)
    split(side, tmp_path / "side.ms", "SIDE", chanbin=2, workers=1)
    (a, data_t), (b, data_s) = (( _column(tmp_path / f, "ANTENNA2"), _column(tmp_path / f, "DATA"))
                                for f in ("tgt.ms", "side.ms"))
    # |gain| 2 everywhere and 4 on the last antenna: the same factors as the target's, on its own visibilities.
    for antenna2, data, level in ((a, data_t, 0.5), (b, data_s, 0.1)):
        cross = _column(tmp_path / ("tgt.ms" if level == 0.5 else "side.ms"), "ANTENNA1") != antenna2
        expected = np.where(antenna2 == len(ANTENNAS) - 1, level / 8.0, level / 4.0)
        np.testing.assert_allclose(np.abs(data[cross]).mean(axis=(1, 2)), expected[cross], rtol=1e-5)

    entries[0]["interp"] = "linear"
    corrected.record_deferred(mms, {names.index("TGT"): entries}, parang=False, write_flags=True)
    assert reference_signature(mms, "TGT", None) != before


def test_an_integration_the_target_does_not_have_is_flagged(tmp_path):
    files = [_idi(tmp_path / "syn_1_1.IDI1", "TGT", skip=2), _idi(tmp_path / "syn_2_1.IDI1", "SIDE")]
    mms, side = tmp_path / "syn.mms", tmp_path / "syn_target_SIDE.mms"
    import_fitsidi(files, mms, nparts=2, workers=1)
    names = read_setup(mms)["field_names"]
    entries = [{"path": str(_gain_table(tmp_path / "cal.G", mms, 2.0)), "interp": "nearest", "calwt": True}]
    with pytest.raises(ValueError, match="no calibration"):
        follow_reference(side, mms, "SIDE", "TGT", workers=1)
    corrected.record_deferred(mms, {names.index("TGT"): entries}, parang=False, write_flags=True)
    stats = follow_reference(side, mms, "SIDE", "TGT", workers=1)
    assert stats["unmatched"] == 2 * 2 * 6 * NBAND
    time = _column(side, "TIME")
    late = np.round(time - time.min(), 1) % 200 < 2 * INTTIM
    assert _column(side, "FLAG")[late].all() and not _column(side, "FLAG")[~late].any()


def test_the_pipeline_calibrates_splits_and_reports_the_other_phase_centres(passes, tmp_path, monkeypatch):
    """Through the dask-ms backend: the import, the split averaged as the target's, the images and the source list;
    done again only when the calibration of the target changed."""
    from vlbipy import dashboard
    from vlbipy.config import load_config
    from vlbipy.observation import Observation
    from vlbipy.vlbiobs import VLBIObs

    work = tmp_path / "syn"
    work.mkdir()
    cfg = load_config({"global": {"work_dir": str(work), "backend": "dask-ms", "observatory": "EVN"},
                       "sources": {"targets": ["TGT"], "phase_calibrators": ["CAL"]}})
    obs = Observation("syn", cfg)
    obs._backend.data.import_data("syn", [], files=passes, scan_gap=15, workers=1, prefer=["TGT"], keep=["CAL"])
    mms, names = work / "syn.mms", SOURCES
    assert sorted(p.name for p in work.glob("*.mms")) == ["syn.mms", "syn_target_SIDE.mms"]
    assert (work / "syn_target_SIDE.mms.flagversions").is_dir()
    obs._metadata = obs._backend.data.get_metadata("syn", [], "EVN")
    assert "SIDE" not in obs.metadata.source_names

    entries = [{"path": str(_gain_table(work / "cal.G", mms, 2.0)), "interp": "nearest", "calwt": True}]
    corrected.record_deferred(mms, {names.index("TGT"): entries}, parang=False, write_flags=True)
    made = obs.export.phase_centres()
    assert made == {"SIDE": str(work / "calibrated_data" / "syn_target_SIDE.ms")}
    data = _column(made["SIDE"], "DATA")
    assert data.shape[1:] == (NCHAN // 4, 4)                                  # [export].target_channel_average
    assert obs.export.phase_centres() == {}
    entries[0]["interp"] = "linear"
    corrected.record_deferred(mms, {names.index("TGT"): entries}, parang=False, write_flags=True)
    assert list(obs.export.phase_centres()) == ["SIDE"]

    cleaned = []
    monkeypatch.setattr(type(obs.clean), "__call__", lambda self, target=None, **kwargs: cleaned.append(target) or [])
    pipeline = VLBIObs("syn", network="EVN", backend="dummy", work_dir=tmp_path / "other")
    assert list(pipeline._image_phase_centres(obs)) == ["SIDE"] and cleaned == ["SIDE"]
    rows = {row["name"]: row for row in dashboard._source_rows(obs, obs.metadata)}
    assert rows["SIDE"]["type"] == rows["TGT"]["type"] and rows["SIDE"]["ra_deg"] == pytest.approx(157.01)

    # An import of the target's pass only: the set of the other phase centre goes too.
    obs._backend.data.import_data("syn", [], files=passes[:1], scan_gap=15, workers=1, delete=True)
    assert [p.name for p in work.glob("*.mms*") if p.is_dir()] and not (work / "syn_target_SIDE.mms").exists()
    assert load_record(work) == {}


# ---------------------------------------------------------------------------
# One measurement set per pass (the CASA backend)
# ---------------------------------------------------------------------------
def test_the_files_are_grouped_so_that_no_group_repeats_a_recording(passes, tmp_path):
    assert separate_passes(passes) == [[passes[0]], [passes[1]]]
    assert separate_passes(passes[:1]) == [passes[:1]]
    assert separate_passes(passes, prefer=["SIDE"]) == [[passes[1]], [passes[0]]]       # the target's pass first
    assert separate_passes(passes, prefer=["TGT", "SIDE"])[0] == [passes[0]]
    # The second half of the observation, in passes of its own: it continues the groups of the first.
    later = [_idi(tmp_path / f"syn_{k}_1.IDI1", on, later=3600.0) for k, on in ((3, "TGT"), (4, "SIDE"))]
    assert separate_passes(passes + later) == [[passes[0], later[0]], [passes[1], later[1]]]
    assert separate_passes([passes[0], later[0]]) == [[passes[0], later[0]]]
    # Names that are not the EVN's: simultaneous files of other frequencies are the bands of one experiment.
    low, high, again = (_idi(tmp_path / f"{name}.idifits", "TGT", freq=freq)
                        for name, freq in (("low", 1.6e9), ("high", 8.4e9), ("again", 1.6e9)))
    assert separate_passes([low, high]) == [[low, high]]
    assert separate_passes([low, again]) == [[low], [again]]


def test_the_tsys_go_into_the_first_file_of_each_pass(passes, tmp_path, monkeypatch):
    from vlbipy.observatories import evn
    calls = []
    monkeypatch.setattr(evn, "_import_casavlbitools", lambda: SimpleNamespace(
        append_tsys=lambda antab, files, replace: calls.append(("tsys", [Path(f).name for f in files], replace)),
        append_gc=lambda antab, file, replace: calls.append(("gc", Path(file).name, replace))))
    (tmp_path / "syn.antab").write_text("")
    evn.EVNObservatory().prepare_for_import(passes, str(tmp_path), project_code="syn", fetch=False)
    assert calls == [("tsys", ["syn_1_1.IDI1"], True), ("gc", "syn_1_1.IDI1", True),
                     ("tsys", ["syn_2_1.IDI1"], True), ("gc", "syn_2_1.IDI1", True)]


def _summary(**times):
    """A metadata summary with one scan per source: ``name=(first time, last time)``."""
    names = list(times)
    return {"field_names": names, "phase_dirs": np.radians([[157.0 + 0.01 * k, 26.0] for k in range(len(names))]),
            "scans": {k + 1: {"fields": [k], "times": np.arange(*times[name], 2.0)} for k, name in enumerate(names)}}


def test_the_reference_of_a_pass_is_the_simultaneous_source_of_the_main_one():
    main = _summary(CAL=(0, 100), T1=(100, 200), T2=(200, 300))
    record, alone = describe_sets(main, {"b.ms": _summary(CAL=(0, 100), P2=(200, 300), ODD=(500, 600)),
                                         "gate.ms": _summary(CAL=(0, 100), T1=(100, 200))})
    assert {name: (c["ms"], c["reference"]) for name, c in record.items()} == {"P2": ("b.ms", "T2")}
    assert alone == ["ODD in b.ms", "gate.ms"]


def test_phase_centres_mixed_in_one_set_are_recognised():
    def scan(source, start, end, antennas=("EF", "WB")):
        return SimpleNamespace(source=source, time_start=start, time_end=end, antennas=list(antennas))
    scans = [scan("CAL", 0, 10), scan("TGT", 10, 20), scan("SIDE", 10, 20), scan("CAL", 20, 30)]
    assert simultaneous_sources(scans) == [("SIDE", "TGT")]
    assert simultaneous_sources([scan("A", 0, 10), scan("B", 0, 10, ("ME", "HH")), scan("C", 9, 20)]) == []


def test_an_interrupted_casa_import_is_not_taken_for_a_finished_one(tmp_path):
    from vlbipy.backends.casa import remove_unfinished, unfinished_marker
    for name in ("syn.ms", "syn_2_1.ms", "syn_2_1.ms_tmp", "syn.mms.data", "other.ms"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "table.dat").write_text("")
    assert not remove_unfinished(tmp_path, "syn") and (tmp_path / "syn.ms").is_dir()       # no marker: finished
    unfinished_marker(tmp_path, "syn").write_text("syn.mms\nsyn_2_1.mms")
    assert remove_unfinished(tmp_path, "syn")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other.ms"]


def test_an_applycal_that_fails_on_a_part_of_a_multi_ms_is_an_error(tmp_path, monkeypatch):
    """CASA only logs it, and the uncalibrated data went on as if they were calibrated."""
    from vlbipy.backends.casa import run_applycal
    from vlbipy.solvers import msio
    mms, errors, calls = tmp_path / "syn.mms", {}, []
    (mms / "SUBMSS").mkdir(parents=True)
    monkeypatch.setattr(msio, "ms_parts", lambda ms: [str(mms / "SUBMSS" / f"p{k}.ms") for k in range(3)])

    def applycal(vis, **params):
        calls.append((Path(vis).name, params))
        if Path(vis).name in errors:
            raise RuntimeError(errors[Path(vis).name])
    tasks = SimpleNamespace(applycal=applycal, flagmanager=lambda **k: calls.append(("flagmanager", k)))
    assert run_applycal(tasks, vis=str(mms), field="TGT", flagbackup=False) == 3
    assert calls == [(f"p{k}.ms", {"field": "TGT", "flagbackup": False}) for k in range(3)]
    errors["p0.ms"] = "Error in data selection specification: MSSelectionNullSelection : zero rows."
    assert run_applycal(tasks, vis=str(mms), field="TGT", flagbackup=True) == 2              # not in that part
    assert [name for name, _ in calls[3:]] == ["flagmanager", "p0.ms", "p1.ms", "p2.ms"]
    errors["p1.ms"] = "Error in Calibrater::setapply."
    with pytest.raises(RuntimeError, match="setapply"):
        run_applycal(tasks, vis=str(mms), field="TGT", flagbackup=False)
    assert run_applycal(tasks, vis=str(tmp_path / "plain.ms"), field="TGT", flagbackup=True) == 1


CASA_SCRIPT = """
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import test_phase_centres as T
from vlbipy.backends.casa import CasaBackend
from vlbipy.casacore_format.table import Table
from vlbipy.models import CalTable
from vlbipy.solvers import workers
from vlbipy.solvers.phase_centres import load_record

work, mms = Path(sys.argv[2]), sys.argv[3] == "mms"
files = sorted(str(f) for f in work.glob("*.IDI1"))
backend = CasaBackend(work_dir=str(work))
jobs, run_jobs = [], workers.run_jobs
workers.run_jobs = lambda function, todo, *a, **k: (jobs.append(len(todo)), run_jobs(function, todo, *a, **k))[1]
backend.data.import_data("syn", [], files=files, mms=mms, prefer=["TGT"])
main, centre = Path(backend.ms_path("syn")), load_record(work)["SIDE"]
own = work / centre["ms"]
out = {"jobs": list(jobs), "left": [str(p.name) for p in work.glob(".*importing")], "imported": backend.data.is_imported("syn"),
       "main": [main.name, sorted(T._sources(main)), int(T._column(main, "TIME").size)],
       "own": [own.name, sorted(T._sources(own)), int(T._column(own, "TIME").size)], "reference": centre["reference"]}
tables = [CalTable(path=str(T._gain_table(work / "cal.G", main, 2.0)), cal_type="gcal", field="CAL", gainfield="CAL",
                   interp="nearest", spwmap=[])]
backend.calibrate.apply("syn", "", tables)
backend.tasks.flagdata(vis=str(main), mode="manual", field="TGT", antenna="EF&WB", spw="0:0~1", flagbackup=False)
for part in T.ms_parts(main):
    backend.tasks.initweights(vis=str(part), wtmode="weight", dowtsp=True)       # what statwt leaves: per channel
meta = backend.data.get_metadata("syn", [], "EVN")
split = {"TGT": backend.export.ms("syn", "TGT", chanbin=2, metadata=meta)}
for turn in range(2):                                                             # it can be repeated
    split["SIDE"] = backend.export.phase_centre("syn", "SIDE", "TGT", centre["ms"], tables=tables, chanbin=2, metadata=meta)
keep = ~np.isin(np.round(T._column(split["TGT"], "TIME") - T._column(split["TGT"], "TIME").min(), 1), [0.0, 200.0])
same = {}
for column in ("FLAG", "WEIGHT", "ANTENNA1", "ANTENNA2", "TIME"):
    a, b = T._column(split["TGT"], column)[keep], T._column(split["SIDE"], column)
    same[column] = bool(a.shape == b.shape and np.allclose(a, b, rtol=1e-5))
out.update(same=same, flagged=float(T._column(split["SIDE"], "FLAG").mean()),
           level=[sorted(set(np.round(np.abs(T._column(split[s], "DATA"))[~T._column(split[s], "FLAG")] / amp, 4).tolist()))
                  for s, amp in (("TGT", 0.5), ("SIDE", 0.1))])
print("RESULT " + json.dumps(out))
"""


@pytest.mark.parametrize("kind", ["mms", "ms"])
def test_casa_imports_one_set_per_pass_and_calibrates_the_phase_centre_as_the_target(passes, tmp_path, kind):
    if subprocess.run([sys.executable, "-c", "import casatasks"], cwd=tmp_path, capture_output=True,
                      check=False).returncode:
        pytest.skip("casatasks not available")
    run = subprocess.run([sys.executable, "-c", CASA_SCRIPT, str(Path(__file__).parent), str(tmp_path), kind], cwd=tmp_path,
                         capture_output=True, text=True, timeout=300, check=False)
    assert run.returncode == 0, run.stderr[-3000:]
    out = json.loads([line for line in run.stdout.splitlines() if line.startswith("RESULT ")][-1][7:])
    per_scan = 6 * NBAND
    assert out["imported"] and out["left"] == [] and out["jobs"] == [2]
    assert out["main"] == [f"syn.{kind}", ["CAL", "TGT"], 4 * NTIME * per_scan]
    assert out["own"] == [f"syn_2_1.{kind}", ["CAL", "SIDE"], (4 * NTIME - 2) * per_scan]
    assert out["reference"] == "TGT" and out["same"] == dict.fromkeys(out["same"], True) and 0 < out["flagged"] < 0.1
    assert out["level"][0] == out["level"][1] and len(out["level"][0]) == 3             # gains of 2 and 4
