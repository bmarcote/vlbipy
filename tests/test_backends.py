"""Tests for the backend registry, component interface, dummy and stub backends."""
import math

import numpy as np
import pytest

from vlbipy.backends import DummyBackend, get_backend
from vlbipy.backends.base import Backend, CalibrationOps, DataOps
from vlbipy.errors import BackendError
from vlbipy.models import CalTable, ObsMetadata, ScanSNRSurvey
from vlbipy.results import Image, SelfcalResult


def test_get_backend_dummy():
    be = get_backend("dummy")
    assert isinstance(be, DummyBackend)
    assert be.kind == "dummy"


def test_get_backend_unknown_raises():
    with pytest.raises(BackendError):
        get_backend("nope")


def test_aips_is_stub():
    with pytest.raises(BackendError):
        get_backend("aips")


def test_casa_backend_needs_casatools():
    """CasaBackend constructs when casatools is present, raises BackendError otherwise."""
    try:
        import casatools  # noqa: F401
        backend = get_backend("casa")
        assert backend.kind == "casa" and backend.requires_data_files
    except ImportError:
        with pytest.raises(BackendError):
            get_backend("casa")


def test_dummy_metadata_deterministic():
    be = get_backend("dummy")
    m1 = be.data.get_metadata("RSM07", ["3C286"], "EVN")
    m2 = be.data.get_metadata("RSM07", ["3C286"], "EVN")
    assert isinstance(m1, ObsMetadata)
    assert m1.n_antennas == m2.n_antennas and m1.n_antennas >= 6
    assert m1.freq_setup.freq_ghz == pytest.approx(1.6)
    assert "3C286" in m1.source_names


def test_dummy_calibration_and_imaging_types():
    be = get_backend("dummy")
    assert isinstance(be.calibrate.initial_calibration("P", "FF", "EF"), CalTable)
    img = be.image.clean("P", "3C286", robust=0.0)
    assert isinstance(img, Image)
    assert img.stats.dynamic_range > 0
    # Lower (more negative) robust -> higher rms than natural weighting.
    hi_res = be.image.clean("P", "3C286", robust=-2.0)
    lo_res = be.image.clean("P", "3C286", robust=2.0)
    assert hi_res.stats.rms > lo_res.stats.rms


def test_dummy_selfcal_returns_result():
    be = get_backend("dummy")
    img = be.image.clean("P", "3C286", robust=0.0)
    res = be.image.selfcal("P", "3C286", image=img)
    assert isinstance(res, SelfcalResult)
    assert len(res.rounds) == 4 + 5


# -- component interface --

def test_backend_exposes_six_components():
    """Every backend carries the same six operation components."""
    be = get_backend("dummy")
    assert set(be.components()) == {"data", "calibrate", "flag", "image", "plot", "export"}
    assert be.data.group == "data" and be.calibrate.group == "calibrate"
    assert be.data.kind == "dummy" and be.data.backend is be


def test_capabilities_report_implemented_operations():
    """capabilities() lists what a backend really implements, without calling anything."""
    caps = get_backend("dummy").capabilities()
    assert "get_metadata" in caps["data"] and "import_data" in caps["data"]
    assert "scan_snr" in caps["calibrate"] and "a_priori" in caps["calibrate"]
    assert "clean" in caps["image"] and "selfcal" in caps["image"]


def test_supports_distinguishes_implemented_from_stub():
    """A partial backend reports only its own overrides as supported."""

    class PartialDataOps(DataOps):
        def get_metadata(self, project_code, source_names, observatory):
            return ObsMetadata(project_code=project_code)

    class PartialBackend(Backend):
        kind = "partial"
        data_ops = PartialDataOps

    be = PartialBackend()
    assert be.supports("data", "get_metadata")
    assert not be.supports("data", "import_data")
    assert not be.supports("calibrate", "bandpass")
    assert be.capabilities()["calibrate"] == []


def test_unimplemented_operation_raises_with_component_and_name():
    """The stub error names the backend, the component and the operation."""

    class BareBackend(Backend):
        kind = "bare"

    with pytest.raises(NotImplementedError, match=r"'bare'.*calibrate\.bandpass"):
        BareBackend().calibrate.bandpass("P", "FF", "EF")


def test_flag_modes_delegate_to_run():
    """Implementing FlagOps.run alone provides every named flagging mode."""
    be = get_backend("dummy")
    assert be.flag.autocorr("P") == be.flag.run("P", "autocorr")
    assert 0.0 <= be.flag.edges("P", edge_fraction=0.1) <= 1.0
    assert 0.0 <= be.flag.aoflagger("P", field="3C345") <= 1.0


# -- per-scan SNR survey --

def test_dummy_scan_snr_shape_and_refant_masking():
    be = get_backend("dummy")
    survey = be.calibrate.scan_snr("RSM07", "3C345", refant="EF")
    assert isinstance(survey, ScanSNRSurvey)
    assert survey.polarizations == ["RR", "LL"]
    assert survey.refant == "EF"
    for pol in survey.polarizations:
        matrix = survey.matrix(pol)
        assert len(matrix) == len(survey.scan_numbers)
        assert all(len(row) == len(survey.antennas) for row in matrix)
    # The reference antenna's own solutions are a sentinel, not a measurement.
    refant_column = survey.antennas.index("EF")
    assert all(math.isnan(row[refant_column]) for row in survey.matrix("RR"))
    assert survey.values_for(antenna="EF") == []


def test_scan_snr_survey_ranking_helpers():
    survey = ScanSNRSurvey(
        project_code="P", scan_numbers=[1, 2], scan_sources=["A", "A"], antennas=["EF", "WB", "XX"],
        snr={"RR": [[100.0, 10.0, float("nan")], [200.0, 20.0, float("nan")]]}, refant="")
    assert survey.median_snr(antenna="EF") == 150.0
    assert survey.median_snr(scan_number=2) == 110.0
    assert survey.rank_scans()[0][0] == 2                 # scan 2 is the better one
    assert [a for a, _ in survey.rank_antennas()] == ["EF", "WB"]
    assert survey.dead_antennas() == ["XX"]               # no solutions at all
    assert math.isnan(survey.median_snr(antenna="XX"))


def test_scan_snr_survey_rejects_unknown_polarization():
    survey = ScanSNRSurvey(project_code="P", antennas=["EF"], snr={"RR": [[5.0]]},
                           scan_numbers=[1], scan_sources=["A"])
    with pytest.raises(KeyError, match="LL"):
        survey.matrix("LL")


# -- metadata enrichment --

def test_metadata_derives_array_geometry():
    """Baseline lengths / resolution come from the ITRF positions in the metadata."""
    meta = get_backend("dummy").data.get_metadata("RSM07", ["3C345"], "EVN")
    assert meta.max_baseline > meta.min_baseline > 0.0
    assert meta.max_baseline > 1e6                        # intercontinental EVN baselines
    assert 0.0 < meta.resolution_mas < meta.largest_angular_scale_mas
    assert len(meta.baseline_lengths()) == meta.n_antennas * (meta.n_antennas - 1) // 2
    assert all(a.mount == "ALT-AZ" and a.n_scans > 0 for a in meta.observed_antennas)


def test_metadata_source_helpers():
    meta = get_backend("dummy").data.get_metadata("RSM07", ["3C345", "J1848+3219"], "EVN")
    assert len(meta.scans_for_source("3C345")) == 3
    assert meta.time_on_source("3C345") == pytest.approx(900.0)
    matrix = meta.antenna_scan_matrix()
    assert set(matrix) == set(meta.antennas)
    assert all(len(row) == meta.n_scans for row in matrix.values())


def test_central_channel_selection():
    casa = pytest.importorskip("vlbipy.backends.casa")
    assert casa.central_channel_selection(32, 0.8) == "*:3~28"
    assert casa.central_channel_selection(64, 0.8) == "*:6~57"
    assert casa.central_channel_selection(32, 1.0) == "*"    # nothing trimmed
    assert casa.central_channel_selection(2, 0.8) == "*"     # too few channels to trim


def test_central_channel_selection_single_channel_uses_everything():
    """A one-channel subband has nothing to trim: every solve must still use it."""
    casa = pytest.importorskip("vlbipy.backends.casa")
    for fraction in (0.5, 0.7, 0.8, 1.0):
        assert casa.central_channel_selection(1, fraction) == "*"
        assert casa.central_channel_selection(3, fraction) == "*"


def _flag_ops():
    """A CasaFlagOps instance for the pure selection logic (no MS or CASA session needed)."""
    casa = pytest.importorskip("vlbipy.backends.casa")
    return casa.CasaFlagOps.__new__(casa.CasaFlagOps)


def test_edge_spw_selection_symmetric_and_asymmetric():
    ops = _flag_ops()
    assert ops._edge_spw_selection("p", n_channels=64, edge_channels=6) == "*:0~5;58~63"
    # Per-antenna trims are asymmetric: only what that station actually needs.
    assert ops._edge_spw_selection("p", n_channels=64, left=4, right=2) == "*:0~3;62~63"
    assert ops._edge_spw_selection("p", n_channels=64, left=0, right=3) == "*:61~63"
    assert ops._edge_spw_selection("p", n_channels=64, left=2, right=0) == "*:0~1"


def test_edge_spw_selection_never_flags_everything():
    """No trim must yield an empty selection, never one that would match all the data."""
    ops = _flag_ops()
    assert ops._edge_spw_selection("p", n_channels=64, left=0, right=0) == ""
    assert ops._edge_spw_selection("p", n_channels=64, edge_channels=0, edge_fraction=0.0) == ""
    # Single- and two-channel subbands have no edge that can be trimmed.
    assert ops._edge_spw_selection("p", n_channels=1, edge_channels=6) == ""
    assert ops._edge_spw_selection("p", n_channels=1, left=1, right=1) == ""
    assert ops._edge_spw_selection("p", n_channels=2, edge_fraction=0.1) == ""


def test_edge_trim_takes_the_consensus_not_the_widest():
    """Phase scatter alone does not widen the trim beyond the amplitude roll-off."""
    import numpy as np
    ops = _flag_ops()
    rng = np.random.default_rng(7)
    n = 64
    # Amplitude rolls off over 4 channels, phase scatter claims 8, the solver claims none.
    amp = 1.0 + rng.normal(0.0, 0.01, n); amp[:4] = 0.01; amp[-4:] = 0.01
    phase = 0.05 + rng.normal(0.0, 0.005, n); phase[:8] = 5.0; phase[-8:] = 5.0
    solved = np.zeros(n)
    left, right = ops._edge_trim(amp, phase, solved, threshold=6.0, max_trim=16, n_channels=n)
    assert (left, right) == (4, 4)      # the median vote, not the widest (8)


def test_edge_trim_follows_an_amplitude_roll_off_alone():
    """A strong station: clean roll-off, flat phases, every channel solved (EB104D TR, left untrimmed)."""
    import numpy as np
    ops = _flag_ops()
    rng = np.random.default_rng(11)
    n = 64
    amp = 1.02 + rng.normal(0.0, 0.01, n)
    amp[:4] = [0.55, 0.70, 0.82, 0.90]; amp[-4:] = [0.92, 0.82, 0.69, 0.56]
    phase = 0.05 + rng.normal(0.0, 0.005, n)
    solved = np.zeros(n)
    assert ops._edge_trim(amp, phase, solved, threshold=6.0, max_trim=16, n_channels=n) == (4, 4)
    # Phase scatter alone never trims; together with unsolved channels it trims beyond the roll-off.
    flat = 1.0 + rng.normal(0.0, 0.01, n)
    phase[:6] = 5.0
    assert ops._edge_trim(flat, phase, solved, threshold=6.0, max_trim=16, n_channels=n) == (0, 0)
    solved[:6] = 1.0
    assert ops._edge_trim(amp, phase, solved, threshold=6.0, max_trim=16, n_channels=n) == (6, 4)


def test_single_channel_subbands_survive_every_channel_decision():
    """A one-channel spectral window: use the channel everywhere, flag nothing."""
    from vlbipy.models import FreqSetup
    casa = pytest.importorskip("vlbipy.backends.casa")
    from vlbipy.statistics import find_flat_range
    freq = FreqSetup(ref_freq=1.6e9, n_subbands=4, n_channels=1, channel_width=1.6e7,
                     polarizations=["RR", "LL"])
    assert len(freq.frequencies_ghz(0)) == 1          # a usable frequency axis
    # Every solve uses the single channel...
    assert casa.central_channel_selection(freq.n_channels, 0.8) == "*"
    # ...and nothing is ever trimmed away from it.
    ops = _flag_ops()
    assert ops._edge_spw_selection("p", n_channels=freq.n_channels, edge_channels=2) == ""
    assert find_flat_range([1.0], threshold=6.0) == (0, 0)


def test_edge_trim_respects_max_trim():
    import numpy as np
    ops = _flag_ops()
    rng = np.random.default_rng(3)
    n = 32
    amp = 1.0 + rng.normal(0.0, 0.01, n); amp[:12] = 0.01
    phase = 0.05 + rng.normal(0.0, 0.005, n); phase[:12] = 5.0
    solved = np.zeros(n); solved[:12] = 1.0
    left, _ = ops._edge_trim(amp, phase, solved, threshold=6.0, max_trim=4, n_channels=n)
    assert left == 4


# -- CASA log collection --

def test_collect_casa_logs_moves_and_never_overwrites(tmp_path):
    """Stray casa*.log files are swept up; a name clash is kept, not clobbered."""
    from vlbipy.tools import collect_casa_logs
    source = tmp_path / "cwd"
    source.mkdir()
    (source / "casa-20260101-120000.log").write_text("first")
    (source / "casa-20260101-120001.log").write_text("second")
    (source / "keep-me.txt").write_text("untouched")
    logs = tmp_path / "proj" / "logs"
    logs.mkdir(parents=True)
    (logs / "casa-20260101-120000.log").write_text("already here")

    moved = collect_casa_logs(logs, search_dirs=[source])
    assert len(moved) == 2
    assert not list(source.glob("casa*.log"))          # cwd is left clean
    assert (source / "keep-me.txt").is_file()          # unrelated files untouched
    assert (logs / "casa-20260101-120000.log").read_text() == "already here"
    assert (logs / "casa-20260101-120000.1.log").read_text() == "first"


def test_collect_casa_logs_skips_its_own_directory(tmp_path):
    """Sweeping the destination itself must not move files onto themselves."""
    from vlbipy.tools import collect_casa_logs
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "casa-20260101-120000.log").write_text("x")
    assert collect_casa_logs(logs, search_dirs=[logs]) == []
    assert (logs / "casa-20260101-120000.log").is_file()


def test_a_worker_appends_to_its_parents_casa_log_instead_of_leaving_one_in_its_cwd(tmp_path):
    """casatools opens a log named for the moment it is imported, in the current directory. Every worker
    imports it, so a run used to leave hundreds of casa-<time>.log files where it was launched; a worker
    now appends to the log its parent exported."""
    pytest.importorskip("casatools")
    import os
    import subprocess
    import sys
    from pathlib import Path
    import vlbipy
    from vlbipy.tools import CASA_LOG_ENV
    cwd = tmp_path / "launched-here"
    cwd.mkdir()
    parent_log = tmp_path / "logs" / "casa-parent.log"
    parent_log.parent.mkdir()
    parent_log.write_text("parent line\n")
    env = dict(os.environ, PYTHONPATH=str(Path(vlbipy.__file__).parent.parent), **{CASA_LOG_ENV: str(parent_log)})
    subprocess.run([sys.executable, "-c", "import vlbipy, casatools"], cwd=cwd, env=env, check=True, timeout=300)
    assert not list(cwd.iterdir())
    text = parent_log.read_text()
    assert text.startswith("parent line\n") and "::casa" in text


def test_the_casa_backend_hands_its_log_on_and_leaves_its_parents_where_it_is(tmp_path, monkeypatch):
    """The backend exports its log path to the processes it starts. A log it inherited from its own parent
    (an epoch process started by the campaign) stays in the parent's directory: the sweep that folds the
    old log in must not move another project's CASA logs into this one."""
    pytest.importorskip("casatools")
    import os
    from pathlib import Path
    import casatasks
    from vlbipy.backends.casa import CasaBackend
    from vlbipy.tools import CASA_LOG_ENV
    parent_logs = tmp_path / "parent" / "logs"
    parent_logs.mkdir(parents=True)
    (parent_logs / "casa-earlier.log").write_text("the parent's")
    parent_log = parent_logs / "casa-parent.log"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(CASA_LOG_ENV, str(parent_log))
    casatasks.casalog.setlogfile(str(parent_log))        # what route_casa_log_from_env did at import

    backend = CasaBackend(work_dir=str(tmp_path / "child"))
    child_log = Path(casatasks.casalog.logfile())
    assert child_log.parent == backend.log_dir()
    assert os.environ[CASA_LOG_ENV] == str(child_log)
    assert (parent_logs / "casa-earlier.log").is_file() and parent_log.is_file()
    assert not list(backend.log_dir().glob("casa-earlier*.log"))


def test_write_callib_declares_each_table(tmp_path):
    """The cal library is the record of what was applied; it must be complete."""
    pytest.importorskip("casatools")
    from vlbipy.backends.casa import CasaBackend
    from vlbipy.models import CalTable

    backend = CasaBackend(work_dir=str(tmp_path))
    tables = [
        CalTable("tsys", path="/c/rsm07.tsys", interp="nearest"),
        CalTable("bpass", path="/c/rsm07.bpass", interp="nearest,nearest"),
        CalTable("mbd", path="/c/rsm07.mbd", interp="linear",
                 gainfield="J1848+3219", spwmap=[0, 0, 0, 0]),
    ]
    path = backend.calibrate.write_callib("rsm07", tables)
    lines = [ln for ln in path.read_text().splitlines() if not ln.startswith("#")]
    assert len(lines) == 3
    # calwt defaults to True, matching CASA: the weights are calibrated with the data.
    assert lines[0] == "caltable='/c/rsm07.tsys' calwt=True tinterp='nearest'"
    # A two-part interp splits into time and frequency interpolation.
    assert "tinterp='nearest' finterp='nearest'" in lines[1]
    # fldmap is how the phase calibrator's solutions reach the target.
    assert "fldmap='J1848+3219'" in lines[2] and "spwmap=[0, 0, 0, 0]" in lines[2]
    # Field-independent tables must carry no fldmap: selecting a field on them
    # matches zero rows and applycal fails.
    assert "fldmap" not in lines[0]


def test_prior_callib_returns_explicit_params_by_default(tmp_path):
    """By default prior tables are passed as aligned parallel parameter lists."""
    pytest.importorskip("casatools")
    from pathlib import Path as P

    from vlbipy.backends.casa import CasaBackend
    from vlbipy.models import CalTable

    backend = CasaBackend(work_dir=str(tmp_path))
    priors = [
        CalTable("tsys", path="/c/rsm07.tsys", interp="nearest"),
        CalTable("bpass", path="/c/rsm07.bpass", interp="nearest,nearest", calwt=False),
    ]
    params = backend.calibrate._prior_callib("rsm07", priors, P("/c/rsm07.mbd"), field="3C286")
    assert "docallib" not in params
    assert params["gaintable"] == ["/c/rsm07.tsys", "/c/rsm07.bpass"]
    assert params["gainfield"] == ["", ""]  # field-independent/no fldmap for solves
    assert params["interp"] == ["nearest", "nearest,nearest"]
    assert params["spwmap"] == [[], []]
    # Solving tasks do not accept calwt.
    assert "calwt" not in params
    # No priors means no apply parameters: the solve runs on raw data.
    assert backend.calibrate._prior_callib("rsm07", [], P("/c/rsm07.sbd")) == {}


def test_prior_callib_callib_path_writes_one_file_per_solve(tmp_path):
    """Optional callib=True writes one cal-library file per solve, named after the table."""
    pytest.importorskip("casatools")
    from pathlib import Path as P

    from vlbipy.backends.casa import CasaBackend
    from vlbipy.models import CalTable

    backend = CasaBackend(work_dir=str(tmp_path))
    priors = [CalTable("tsys", path="/c/rsm07.tsys", interp="nearest")]
    params = backend.calibrate._prior_callib("rsm07", priors, P("/c/rsm07.mbd"),
                                                field="3C286", callib=True)
    assert params["docallib"] is True
    written = P(params["callib"])
    assert written.is_file() and written.name == "rsm07.mbd.txt"
    assert "rsm07.tsys" in written.read_text()


def test_write_callib_resolves_per_field_for_phase_referencing(tmp_path):
    """Callib mode resolves fldmap per field: nearest for self, phasecal for target."""
    pytest.importorskip("casatools")
    from vlbipy.backends.casa import CasaBackend
    from vlbipy.models import CalTable

    backend = CasaBackend(work_dir=str(tmp_path))
    tables = [
        CalTable("tsys", path="/c/x.tsys", interp="nearest", field=""),
        CalTable("mbd", path="/c/x.mbd", interp="linear",
                 field="3C286,J1048+7143", gainfield="J1048+7143"),
    ]
    target_lines = [ln for ln in backend.calibrate.write_callib("p", tables, field="R20181030")
                    .read_text().splitlines() if not ln.startswith("#")]
    # Target field uses the stored phase-calibrator mapping on the MBD table.
    assert "fldmap='J1048+7143'" in target_lines[1]
    # Field-independent table carries no fldmap.
    assert "fldmap" not in target_lines[0]

    self_lines = [ln for ln in backend.calibrate.write_callib("p", tables, field="3C286")
                  .read_text().splitlines() if not ln.startswith("#")]
    # A field contained in the table uses its own (nearest) solutions.
    assert "fldmap='nearest'" in self_lines[1]


def test_write_callib_honours_calwt_per_table(tmp_path):
    """calwt is per table and defaults to True; False must be written through."""
    pytest.importorskip("casatools")
    from vlbipy.backends.casa import CasaBackend
    from vlbipy.models import CalTable

    backend = CasaBackend(work_dir=str(tmp_path))
    path = backend.calibrate.write_callib("rsm07", [
        CalTable("tsys", path="/c/rsm07.tsys"),
        CalTable("mbd", path="/c/rsm07.mbd", calwt=False),
    ])
    lines = [ln for ln in path.read_text().splitlines() if not ln.startswith("#")]
    assert "calwt=True" in lines[0]
    assert "calwt=False" in lines[1]
    # It survives the round-trip through the persisted chain.
    assert CalTable.from_dict(CalTable("mbd", calwt=False).to_dict()).calwt is False
    assert CalTable.from_dict({"cal_type": "tsys"}).calwt is True


def _cal_ops():
    """A CasaCalibrationOps instance for pure helper logic tests."""
    casa = pytest.importorskip("vlbipy.backends.casa")
    return casa.CasaCalibrationOps.__new__(casa.CasaCalibrationOps)


def test_resolve_table_gainfield_respects_field_independence_and_self_solve():
    """Field-independent tables stay empty; self-solved fields use nearest."""
    ops = _cal_ops()
    tsys = CalTable("tsys", path="/c/x.tsys", field="3C286,J1048+7143")
    mbd = CalTable("mbd", path="/c/x.mbd", field="3C286,J1048+7143",
                   gainfield="J1048+7143")

    assert ops._resolve_table_gainfield(tsys, "3C286") == ""
    assert ops._resolve_table_gainfield(tsys, "") == ""
    assert ops._resolve_table_gainfield(mbd, "3C286") == "nearest"
    assert ops._resolve_table_gainfield(mbd, "J1048+7143") == "nearest"
    # A target/non-solved field uses the stored phase-calibrator mapping.
    assert ops._resolve_table_gainfield(mbd, "R20181030") == "J1048+7143"
    # Empty apply field falls back to the table's stored mapping.
    assert ops._resolve_table_gainfield(mbd, "") == "J1048+7143"


def test_compile_apply_params_explicit_lists_aligned():
    """Explicit params preserve list alignment and per-table values."""
    ops = _cal_ops()
    tables = [
        CalTable("tsys", path="/c/x.tsys", interp="nearest", field="3C286"),
        CalTable("mbd", path="/c/x.mbd", interp="linear", field="3C286",
                 gainfield="J1048+7143", spwmap=[0, 0, 0, 0], calwt=False),
    ]
    params = ops._compile_apply_params("p", tables, "R20181030", include_calwt=True)
    assert params["gaintable"] == ["/c/x.tsys", "/c/x.mbd"]
    assert params["gainfield"] == ["", "J1048+7143"]  # mbd target uses phase cal
    assert params["interp"] == ["nearest", "linear"]
    assert params["spwmap"] == [[], [0, 0, 0, 0]]
    assert params["calwt"] == [True, False]
    assert "docallib" not in params


def test_compile_apply_params_omits_calwt_for_solve():
    """Solving tasks do not accept calwt; the helper leaves it out."""
    ops = _cal_ops()
    tables = [CalTable("tsys", path="/c/x.tsys", interp="nearest", field="")]
    params = ops._compile_apply_params("p", tables, "3C286", include_calwt=False)
    assert "calwt" not in params
    assert params["gaintable"] == ["/c/x.tsys"]


def test_compile_apply_params_callib_returns_docallib():
    """Optional callib mode writes a cal-library file and returns docallib/callib."""
    ops = _cal_ops()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        ops._backend = type("B", (), {"work_dir": __import__("pathlib").Path(tmp)})()
        tables = [CalTable("tsys", path="/c/x.tsys", interp="nearest", field="")]
        params = ops._compile_apply_params("p", tables, "3C286", callib=True,
                                           filename="callibs/solve.txt")
        assert params == {"docallib": True, "callib": __import__("os").path.join(tmp, "callibs", "solve.txt")}


def test_apply_loops_over_observed_sources_when_field_is_empty(tmp_path):
    """apply(field='') calls applycal once per observed source field."""
    casa = pytest.importorskip("vlbipy.backends.casa")
    from vlbipy.models import CalTable, ObsMetadata, Scan

    class FakeBackend:
        def __init__(self, scans):
            self.work_dir = tmp_path
            self.data = self
            self.tasks = self
            self.scans = scans
            self.calls = []

        def ms_path(self, code):
            return self.work_dir / f"{code}.ms"

        def caldir(self):
            return self.work_dir / "caltables"

        def get_metadata(self, *args, **kwargs):
            return ObsMetadata(project_code="p", scans=self.scans)

        def applycal(self, **kwargs):
            self.calls.append(kwargs)

    ops = casa.CasaCalibrationOps.__new__(casa.CasaCalibrationOps)
    ops._backend = FakeBackend([
        Scan(scan_number=1, source="3C286", time_start=0.0, time_end=100.0),
        Scan(scan_number=2, source="R20181030", time_start=100.0, time_end=200.0),
    ])
    (tmp_path / "p.ms").mkdir()
    caldir = tmp_path / "caltables"
    caldir.mkdir()
    tsys = CalTable("tsys", path=str(caldir / "x.tsys"), interp="nearest", field="")
    mbd = CalTable("mbd", path=str(caldir / "x.mbd"), interp="linear",
                   field="3C286", gainfield="3C286")
    for table in (tsys, mbd):
        (caldir / table.path).mkdir()

    ops.apply("p", "", [tsys, mbd], callib=False)
    assert len(ops.backend.calls) == 2
    fields = [c["field"] for c in ops.backend.calls]
    assert sorted(fields) == ["3C286", "R20181030"]
    # calibrators use nearest, targets use the stored mapping.
    calibrator_call = next(c for c in ops.backend.calls if c["field"] == "3C286")
    assert calibrator_call["gainfield"] == ["", "nearest"]
    target_call = next(c for c in ops.backend.calls if c["field"] == "R20181030")
    assert target_call["gainfield"] == ["", "3C286"]
    # applycal always receives calwt; explicit mode has no docallib.
    for call in ops.backend.calls:
        assert call["calwt"] == [True, True]
        assert "docallib" not in call


def test_self_solved_field_takes_its_own_scan_solution():
    """A field corrected with its own solutions uses them 'nearest' in time, not interpolated.

    Linear interpolation between scans of the same field flags an antenna with a single
    good solution there (EM163: HH and IB on the one fringe-finder scan with every antenna).
    """
    ops = _cal_ops()
    mbd = CalTable("mbd", path="/c/x.mbd", interp="linear,linear", field="3C286,J1048+7143",
                   gainfield="J1048+7143", spwmap=[0, 0, 0, 0], calwt=False)
    own = ops._compile_apply_params("p", [mbd], "3C286")
    assert (own["gainfield"], own["interp"]) == (["nearest"], ["nearest,linear"])
    target = ops._compile_apply_params("p", [mbd], "R20181030")
    assert (target["gainfield"], target["interp"]) == (["J1048+7143"], ["linear,linear"])


def test_tables_for_field_respects_apply_to():
    """A table restricted with apply_to must not be applied to other fields."""
    from vlbipy.backends.casa import CasaCalibrationOps
    from vlbipy.models import CalTable
    everywhere = CalTable(cal_type="selfamp_FF", path="ff.G", field="FF")
    restricted = CalTable(cal_type="selfphase_PC", path="pc.G", field="PC", apply_to="PC,TARGET,CHECK")
    pick = CasaCalibrationOps._tables_for_field
    assert [t.cal_type for t in pick([everywhere, restricted], "FF")] == ["selfamp_FF"]
    assert [t.cal_type for t in pick([everywhere, restricted], "TARGET")] == ["selfamp_FF", "selfphase_PC"]
    assert len(pick([everywhere, restricted], "")) == 2


def _casa_ops_without_backend(cls):
    """An ops object with no backend, for the pure-numpy helpers."""
    return cls.__new__(cls)


def test_spike_departures_reports_bins_and_their_size():
    from vlbipy.backends.casa import CasaFlagOps
    import numpy as np
    rng = np.random.default_rng(3)
    amplitude = 1.0 + 0.01 * rng.standard_normal((80, 16))
    amplitude[[10, 40]] *= 0.5                       # two dropouts of 50%
    ops = _casa_ops_without_backend(CasaFlagOps)
    bins, relative = ops._spike_departures(amplitude, np.isfinite(amplitude), 5.0, 9)
    assert set(bins) == {10, 40}
    assert relative.shape == (80,) and abs(relative[10] + 0.5) < 0.05
    assert list(ops._spike_bins(amplitude, np.isfinite(amplitude), 5.0, 9)) == list(bins)


def test_scalar_bandpass_is_normalised_per_antenna(tmp_path, monkeypatch):
    """Each antenna's subbands are levelled around 1; only a subband a factor 2 off is flagged."""
    import numpy as np
    from vlbipy.backends.casa import CasaCalibrationOps

    class FakeTable:
        store = {"CPARAM": None, "FLAG": None, "ANTENNA1": None, "SPECTRAL_WINDOW_ID": None}

        def open(self, path, nomodify=True):
            return True

        def getcol(self, name):
            return FakeTable.store[name].copy()

        def putcol(self, name, value):
            FakeTable.store[name] = np.array(value)

        def close(self):
            pass

    antennas = np.repeat([0, 1], 4)                                   # two antennas, four subbands each
    amplitude = np.array([0.40, 0.44, 0.36, 0.40, 1.2, 1.3, 1.25, 0.3])
    FakeTable.store.update(CPARAM=np.tile(amplitude.astype(complex), (2, 1, 1)), FLAG=np.zeros((2, 1, 8), bool),
                           ANTENNA1=antennas, SPECTRAL_WINDOW_ID=np.tile(np.arange(4), 2))
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(FakeTable)})()})()
    monkeypatch.setattr(ops, "_table_antenna_names", lambda path: ["AA", "BB"])
    dropped, filled = ops._normalise_per_antenna(tmp_path, max_factor=2.0)
    gains, flags = np.abs(FakeTable.store["CPARAM"][0, 0]), FakeTable.store["FLAG"][0, 0]
    assert np.allclose(gains[:4], [1.0, 1.1, 0.9, 1.0])               # antenna level 0.40 removed, steps kept
    assert not flags[:7].any() and flags[7]                            # 0.3 against ~1.22 is a factor 4: flagged
    assert dropped == ["BB spw 3 pol 0", "BB spw 3 pol 1"] and filled == []



def test_scalar_bandpass_flags_by_signal_not_by_gain(tmp_path, monkeypatch):
    """A subband well below its antenna's level but with the SNR of the others is corrected (a wrong Tsys); one
    whose SNR collapsed is flagged (no signal), whatever its gain."""
    import numpy as np
    from vlbipy.backends.casa import CasaCalibrationOps

    class FakeTable:
        store: dict = {}

        def open(self, path, nomodify=True):
            return True

        def getcol(self, name):
            return FakeTable.store[name].copy()

        def putcol(self, name, value):
            FakeTable.store[name] = np.array(value)

        def close(self):
            pass

    #   AA: subbands 1-2 at 0.44 of the level with full SNR (RM015 T6); BB: subband 0 at 0.6 with SNR 13 (RM015 Mc)
    amplitude = np.array([1.0, 0.44, 0.44, 1.0, 0.6, 1.0, 1.05, 0.95])
    snr = np.array([150.0, 140, 160, 150, 13, 150, 160, 155])
    FakeTable.store.update(CPARAM=np.tile(amplitude.astype(complex), (2, 1, 1)), FLAG=np.zeros((2, 1, 8), bool),
                           SNR=np.tile(snr, (2, 1, 1)), FIELD_ID=np.zeros(8, int),
                           ANTENNA1=np.repeat([0, 1], 4), SPECTRAL_WINDOW_ID=np.tile(np.arange(4), 2))
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(FakeTable)})()})()
    monkeypatch.setattr(ops, "_table_antenna_names", lambda path: ["AA", "BB"])
    dropped, _ = ops._normalise_per_antenna(tmp_path)
    flags = FakeTable.store["FLAG"][0, 0]
    assert not flags[:4].any()                                         # T6-like: levelled, not flagged
    assert flags[4] and not flags[5:].any()                            # Mc-like: flagged on its SNR
    assert dropped == ["BB spw 0 pol 0", "BB spw 0 pol 1"]


def test_scalar_bandpass_leaves_unsolved_solutions_at_one(tmp_path, monkeypatch):
    """An antenna/subband the solver flagged gets gain 1, unflagged; a wholly unsolved antenna too."""
    import numpy as np
    from vlbipy.backends.casa import CasaCalibrationOps

    class FakeTable:
        store: dict = {}

        def open(self, path, nomodify=True):
            return True

        def getcol(self, name):
            return FakeTable.store[name].copy()

        def putcol(self, name, value):
            FakeTable.store[name] = np.array(value)

        def close(self):
            pass

    amplitude = np.array([0.40, 0.44, 0.0, 0.40, 0.0, 0.0, 0.0, 0.0])
    flags = np.zeros((2, 1, 8), bool)
    flags[:, 0, 2] = True                                             # AA spw 2 unsolved
    flags[:, 0, 4:] = True                                            # BB unsolved everywhere
    FakeTable.store.update(CPARAM=np.tile(amplitude.astype(complex), (2, 1, 1)), FLAG=flags,
                           ANTENNA1=np.repeat([0, 1], 4), SPECTRAL_WINDOW_ID=np.tile(np.arange(4), 2))
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(FakeTable)})()})()
    monkeypatch.setattr(ops, "_table_antenna_names", lambda path: ["AA", "BB"])
    dropped, filled = ops._normalise_per_antenna(tmp_path, fill_unsolved=True)
    gains = FakeTable.store["CPARAM"][0, 0]
    assert not FakeTable.store["FLAG"].any() and dropped == []
    assert np.allclose(np.abs(gains[[0, 1, 3]]), [0.40 / 0.40, 1.1, 1.0])  # solved ones levelled as before
    assert np.allclose(gains[[2, 4, 5, 6, 7]], 1.0)
    assert len(filled) == 10 and "AA spw 2 pol 0" in filled and "BB spw 3 pol 1" in filled
    assert CasaCalibrationOps._summarise_labels(filled) == "AA (2), BB (8)"


class _FakeCalTables:
    """casatools-like ``table`` over in-memory columns, one store per path."""
    stores: dict = {}

    def open(self, path, nomodify=True):
        self.path = str(path)
        return self.path in _FakeCalTables.stores

    def colnames(self):
        return list(_FakeCalTables.stores[self.path])

    def getcol(self, name):
        return _FakeCalTables.stores[self.path][name].copy()

    def putcol(self, name, value):
        _FakeCalTables.stores[self.path][name] = np.array(value)

    def close(self):
        pass


def _fringe_store(antennas, scans, solved, fparam=0.0, delays=None):
    """Columns of a fringe table with one row per (antenna, scan); ``solved`` is a boolean per row.

    The scan number doubles as the solution time; ``delays`` (ns, one per row) go into both polarizations.
    """
    nrow = len(antennas)
    flag = np.broadcast_to(~np.asarray(solved, bool), (8, 1, nrow)).copy()
    fpar = np.full((8, 1, nrow), fparam, dtype=float)
    if delays is not None:
        fpar[[1, 5], 0] = np.asarray(delays, float)
    return {"ANTENNA1": np.asarray(antennas), "ANTENNA2": np.zeros(nrow, int), "SCAN_NUMBER": np.asarray(scans),
            "TIME": np.asarray(scans, float) * 600.0, "FIELD_ID": np.zeros(nrow, int),
            "SPECTRAL_WINDOW_ID": np.zeros(nrow, int), "FLAG": flag, "FPARAM": fpar,
            "SNR": np.where(flag, 0.0, 9.0)}


def _fringe_ops(monkeypatch):
    from vlbipy.backends.casa import CasaCalibrationOps
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(_FakeCalTables)})()})()
    monkeypatch.setattr(ops, "_table_antenna_names", lambda path: ["AA", "BB", "CC"])
    return ops


def test_fringe_retry_adopts_an_antenna_it_recovers_and_drops_one_it_does_not(tmp_path, monkeypatch):
    """BB (1 of 4 scans at SNR 5) reaches 3 of 4 at SNR 3 and is adopted; CC stays at 1 of 4 and is not."""
    from vlbipy.models import ObsMetadata, Scan
    ops = _fringe_ops(monkeypatch)
    main, retry = tmp_path / "X.mbd", tmp_path / "X.mbd.retry"
    scans = [1, 2, 3, 4]
    antennas = np.repeat([0, 1, 2], 4)
    _FakeCalTables.stores = {str(main): _fringe_store(antennas, scans * 3, [1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0],
                                                      fparam=1.0)}
    meta = ObsMetadata.__new__(ObsMetadata)
    meta.scans = [Scan(scan_number=n, source="CAL", antennas=["AA", "BB", "CC"]) for n in scans]
    meta.scans.append(Scan(scan_number=9, source="TARGET", antennas=["AA", "BB", "CC"]))
    calls = []

    def fake_fringefit(project_code, params, gaintable, *, field="", callib=False):
        calls.append(params)
        # Scans 2, 3 and 4 re-solved: BB gains scans 2 and 3, CC nothing; AA's rows differ but must not be used.
        retry.mkdir()
        _FakeCalTables.stores[str(retry)] = _fringe_store(np.repeat([0, 1, 2], 3), [2, 3, 4] * 3,
                                                          [1, 1, 1, 1, 1, 0, 0, 0, 0], fparam=2.0)

    monkeypatch.setattr(ops, "_fringefit", fake_fringefit)
    adopted = ops._retry_weak_antennas("X", {"caltable": str(main), "minsnr": 5.0}, [], meta, field="CAL",
                                       callib=False, minsnr=3.0, keep_fraction=0.5, max_delay_step=2.0)
    assert adopted == ["BB"]
    assert calls[0]["minsnr"] == 3.0 and calls[0]["scan"] == "1,2,3,4" and not retry.exists()
    store = _FakeCalTables.stores[str(main)]
    solved = ~store["FLAG"].reshape(-1, 12).all(axis=0)
    assert list(solved) == [1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0]
    assert list(store["FPARAM"][0, 0]) == [1.0] * 5 + [2.0, 2.0] + [1.0] * 5   # only BB's recovered rows copied


def test_fringe_retry_skips_the_scans_an_antenna_had_no_data_on(tmp_path, monkeypatch):
    """A native table's SNR 0 is "no data": a lower threshold cannot find a fringe there, so only the scans
    with a peak below minsnr are solved again, and none at all when every weak antenna is dead."""
    from vlbipy.backends.casa import CasaCalibrationOps
    from vlbipy.models import ObsMetadata, Scan
    ops = _fringe_ops(monkeypatch)
    main = tmp_path / "X.mbd"
    monkeypatch.setattr(CasaCalibrationOps, "_native_fringe_tables", {str(main)})
    scans = [1, 2, 3, 4]
    store = _fringe_store(np.repeat([0, 1, 2], 4), scans * 3, [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    store["SNR"][:, :, 5:7] = 4.0                  # BB: peaks below minsnr on scans 2 and 3; CC: no data at all
    _FakeCalTables.stores = {str(main): store}
    meta = ObsMetadata.__new__(ObsMetadata)
    meta.scans = [Scan(scan_number=n, source="CAL", antennas=["AA", "BB", "CC"]) for n in scans]
    calls = []
    monkeypatch.setattr(ops, "_fringefit", lambda project_code, params, *a, **k: calls.append(params))
    monkeypatch.setattr(ops, "_solved_scans", lambda path: {"AA": set(scans), "BB": {1}} if path == main else {})
    ops._retry_weak_antennas("X", {"caltable": str(main), "minsnr": 5.0}, [], meta, field="CAL", callib=False,
                             minsnr=3.0, keep_fraction=0.5)
    assert [c["scan"] for c in calls] == ["2,3"]
    store["SNR"][:, :, 5:7] = 0.0                  # BB dead as well: nothing is solved again
    calls.clear()
    assert ops._retry_weak_antennas("X", {"caltable": str(main), "minsnr": 5.0}, [], meta, field="CAL",
                                    callib=False, minsnr=3.0, keep_fraction=0.5) == []
    assert calls == []
    monkeypatch.setattr(CasaCalibrationOps, "_native_fringe_tables", set())   # a CASA table: every scan
    ops._retry_weak_antennas("X", {"caltable": str(main), "minsnr": 5.0}, [], meta, field="CAL", callib=False,
                             minsnr=3.0, keep_fraction=0.5)
    assert [c["scan"] for c in calls] == ["1,2,3,4"]


def test_fringe_retry_does_nothing_when_every_antenna_is_mostly_solved(tmp_path, monkeypatch):
    from vlbipy.models import ObsMetadata, Scan
    ops = _fringe_ops(monkeypatch)
    main = tmp_path / "X.mbd"
    _FakeCalTables.stores = {str(main): _fringe_store([0, 0, 1, 1], [1, 2, 1, 2], [1, 1, 1, 0])}
    meta = ObsMetadata.__new__(ObsMetadata)
    meta.scans = [Scan(scan_number=n, source="CAL", antennas=["AA", "BB"]) for n in (1, 2)]
    monkeypatch.setattr(ops, "_fringefit", lambda *a, **k: pytest.fail("no retry expected"))
    assert ops._retry_weak_antennas("X", {"caltable": str(main), "minsnr": 5.0}, [], meta, field="CAL",
                                    callib=False, minsnr=3.0, keep_fraction=0.5) == []


def test_baseline_coherence_separates_signal_from_noise():
    import numpy as np
    from vlbipy.backends.casa import CasaFlagOps
    rng = np.random.default_rng(5)
    noise = rng.standard_normal((40, 256)) + 1j * rng.standard_normal((40, 256))
    assert CasaFlagOps._baseline_coherence(noise) < 0.2
    assert CasaFlagOps._baseline_coherence(10.0 + 0.3 * noise) > 0.9


def test_dask_ms_backend_always_images_with_difmap(tmp_path):
    """Under dask-ms every imaging request is redirected to difmapy; other backends honour the request."""
    from types import SimpleNamespace
    from vlbipy.backends.base import Backend
    from vlbipy.backends.dask_ms import DaskMsBackend
    from vlbipy.namespaces import CleanNamespace
    assert Backend.imager is None and DaskMsBackend.imager == "difmap"
    fixed = SimpleNamespace(_backend=SimpleNamespace(imager="difmap", kind="dask-ms"), _code="TS01")
    free = SimpleNamespace(_backend=SimpleNamespace(imager=None, kind="casa"), _code="TS01")
    for requested in ("tclean", "wsclean", "difmap"):
        assert CleanNamespace._backend_imager(fixed, requested) == "difmap"
        assert CleanNamespace._backend_imager(free, requested) == requested


def test_missing_difmapy_is_reported_clearly(monkeypatch):
    """A 'difmapy' directory on the path imports as an empty namespace package: that must not pass for the package."""
    import sys
    import types
    import pytest
    from vlbipy.backends import difmap
    from vlbipy.errors import BackendError
    shell = types.ModuleType("difmapy")
    shell.__path__ = ["/somewhere/difmapy"]
    monkeypatch.setitem(sys.modules, "difmapy", shell)
    with pytest.raises(BackendError, match="difmapy is not installed.*/somewhere/difmapy"):
        difmap._load_difmapy()


def test_gain_record_lists_every_station_per_if(tmp_path):
    """The gain record holds one amplitude correction per station and IF, plus medians and Bayesian extras."""
    import json
    from types import SimpleNamespace
    from vlbipy.backends import difmap
    per_if = {"EF": [1.0, 1.02, 0.98, 1.0], "HH": [1.2, 1.25, 1.15, 1.2]}
    obs = SimpleNamespace(source="3C345", station_gains=lambda per_if=False: per_if and globals_per_if)
    globals_per_if = per_if
    amplitude = {"report": {"if_freqs_hz": [1.6e9, 1.63e9, 1.66e9, 1.69e9],
                            "stations": [{"station": "EF", "sigma": 0.07, "p_correction": 0.5},
                                         {"station": "HH", "sigma": float("nan"), "p_correction": 0.99}]}}
    path = tmp_path / "x.gains.json"
    record = difmap.write_gain_record(obs, str(path), amplitude)
    assert json.loads(path.read_text()) == record and "NaN" not in path.read_text()
    assert record["sigma"] == {"EF": 0.07, "HH": None}          # no solution -> null, valid JSON
    assert record["gain_per_if"] == per_if and record["antennas"] == ["EF", "HH"]
    assert record["gain_median"] == {"EF": 1.0, "HH": 1.2} and record["p_correction"]["HH"] == 0.99
    assert len(record["if_freqs_hz"]) == 4 and "multiplied" in record["convention"]
    assert difmap.IMAGE_PIXELS == 8192


def test_fringe_retry_rejects_noise_detections_and_flags_the_antenna(tmp_path, monkeypatch):
    """BB "solved" on every scan at SNR 3, but its delays jump ~100 ns: noise. It is lost - all flagged."""
    from vlbipy.models import ObsMetadata, Scan
    ops = _fringe_ops(monkeypatch)
    main, retry = tmp_path / "X.mbd", tmp_path / "X.mbd.retry"
    scans = list(range(1, 9))
    good_delays = 1.0 + 0.05 * np.arange(8)                           # AA: smooth
    noise = np.array([80.0, -120.0, 30.0, 140.0, -60.0, 10.0, -150.0, 95.0])
    _FakeCalTables.stores = {str(main): _fringe_store(np.repeat([0, 1], 8), scans * 2, [1] * 8 + [1, 1, 1, 0, 0, 0, 0, 0],
                                                      delays=np.concatenate([good_delays, noise]))}
    meta = ObsMetadata.__new__(ObsMetadata)
    meta.scans = [Scan(scan_number=n, source="CAL", antennas=["AA", "BB"]) for n in scans]

    def fake_fringefit(project_code, params, gaintable, *, field="", callib=False):
        retry.mkdir()
        _FakeCalTables.stores[str(retry)] = _fringe_store(np.repeat([0, 1], 5), scans[3:] * 2, [1] * 10,
                                                          delays=np.concatenate([good_delays[3:], noise[3:]]))

    monkeypatch.setattr(ops, "_fringefit", fake_fringefit)
    adopted = ops._retry_weak_antennas("X", {"caltable": str(main), "minsnr": 5.0}, [], meta, field="CAL",
                                       callib=False, minsnr=3.0, keep_fraction=0.5, max_delay_step=2.0)
    assert adopted == []
    flags = _FakeCalTables.stores[str(main)]["FLAG"].reshape(-1, 16).all(axis=0)
    assert not flags[:8].any() and flags[8:].all()                    # AA untouched; every BB solution flagged


def test_fringe_retry_judges_each_source_on_its_own(tmp_path, monkeypatch):
    """RSM06B: BB is detected on the fringe finder (scan 1) and only noise on the phase calibrator (2-9).

    Only its phase-calibrator solutions are flagged: the fringe-finder one stays for the bandpass.
    """
    from vlbipy.models import ObsMetadata, Scan
    ops = _fringe_ops(monkeypatch)
    main, retry = tmp_path / "X.mbd", tmp_path / "X.mbd.retry"
    scans = list(range(1, 10))
    smooth = 1.0 + 0.05 * np.arange(9)
    noise = np.array([1.0, 80.0, -120.0, 30.0, 140.0, -60.0, 10.0, -150.0, 95.0])   # scan 1: a real detection
    _FakeCalTables.stores = {str(main): _fringe_store(np.repeat([0, 1], 9), scans * 2,
                                                      [1] * 9 + [1, 1, 1, 1, 0, 0, 0, 0, 0],
                                                      delays=np.concatenate([smooth, noise]))}
    meta = ObsMetadata.__new__(ObsMetadata)
    meta.scans = [Scan(scan_number=n, source="FF" if n == 1 else "CAL", antennas=["AA", "BB"]) for n in scans]

    def fake_fringefit(project_code, params, gaintable, *, field="", callib=False):
        assert params["scan"] == "5,6,7,8,9"                            # only BB's unsolved CAL scans
        retry.mkdir()
        _FakeCalTables.stores[str(retry)] = _fringe_store(np.repeat([0, 1], 5), scans[4:] * 2, [1] * 10,
                                                          delays=np.concatenate([smooth[4:], noise[4:]]))

    monkeypatch.setattr(ops, "_fringefit", fake_fringefit)
    adopted = ops._retry_weak_antennas("X", {"caltable": str(main), "minsnr": 5.0}, [], meta, field="FF,CAL",
                                       callib=False, minsnr=3.0, keep_fraction=0.5, max_delay_step=2.0)
    assert adopted == []
    flags = _FakeCalTables.stores[str(main)]["FLAG"].reshape(-1, 18).all(axis=0)
    assert not flags[:9].any()                                          # AA untouched
    assert not flags[9] and flags[10:].all()                            # BB: fringe finder kept, CAL flagged


def test_median_delay_step_ignores_too_short_series():
    from vlbipy.backends.casa import CasaCalibrationOps
    assert CasaCalibrationOps._median_delay_step({("A", 0): [(0.0, 1.0), (1.0, 9.0)]}) == float("inf")
    assert abs(CasaCalibrationOps._median_delay_step({("A", 0): [(2.0, 1.2), (0.0, 1.0), (1.0, 1.1)]}) - 0.1) < 1e-9


def test_noise_departures_ignore_sample_count_and_catch_excess_noise():
    import numpy as np

    from vlbipy.backends.casa import CasaFlagOps

    rng = np.random.default_rng(3)
    n_time, n_chan = 200, 32
    # Pure noise whose bins average 1 to 9 samples: the amplitude level swings by 3x with the count alone.
    counts = rng.integers(1, 10, size=(n_time, 1)) * np.ones((1, n_chan), dtype=int)
    noise = (rng.standard_normal((n_time, n_chan)) + 1j * rng.standard_normal((n_time, n_chan))) / np.sqrt(counts)
    noise[[40, 120]] *= 6.0                       # two bins far noisier than their samples allow
    amplitude = np.abs(noise)
    ops = _casa_ops_without_backend(CasaFlagOps)
    bins = ops._noise_departures(amplitude, counts, np.isfinite(amplitude), 5.0, 9)
    assert set(bins.tolist()) == {40, 120}
    # The level-based test, on the same baseline, condemns bins for their sample count.
    spikes, _ = ops._spike_departures(amplitude, np.isfinite(amplitude), 5.0, 9)
    assert len(spikes) > 2


def test_structure_signature_ignores_data_writes_but_not_structure(tmp_path):
    import os

    from vlbipy.backends.casa import _structure_signature

    ms = tmp_path / "x.ms"
    for table in (ms, ms / "ANTENNA", ms / "HISTORY"):
        table.mkdir(parents=True, exist_ok=True)
        (table / "table.dat").write_bytes(b"0" * 100)
    before = _structure_signature(ms)

    def touch(path):
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))

    touch(ms / "table.dat")                       # flushed after a flag write: same size
    touch(ms / "HISTORY" / "table.dat")           # a task logged itself
    frozen = ms / ".vlbipy_corrected" / "tables" / "abc" / "x.mbd"
    frozen.mkdir(parents=True)
    (frozen / "table.dat").write_bytes(b"1")      # a deferred apply froze its tables in the set
    assert _structure_signature(ms) == before
    (ms / "table.dat").write_bytes(b"0" * 120)    # more rows or columns
    assert _structure_signature(ms) != before
    (ms / "table.dat").write_bytes(b"0" * 100)
    touch(ms / "ANTENNA" / "table.dat")           # a subtable edited
    assert _structure_signature(ms) != before


def test_an_undetected_antenna_keeps_its_reliable_fringe_solutions(tmp_path, monkeypatch):
    """RSM06A: BB's delays are noise on the phase calibrator, so its solutions are flagged - except the one at SNR 800
    (a fringe finder), which is a real detection and must survive for the bandpass and the second SBD."""
    from vlbipy.backends.casa import RELIABLE_FRINGE_SNR
    from vlbipy.models import ObsMetadata, Scan
    ops = _fringe_ops(monkeypatch)
    main, retry = tmp_path / "X.mbd", tmp_path / "X.mbd.retry"
    scans = [1, 2, 3, 4, 5, 6]
    antennas = np.repeat([0, 1], 6)
    store = _fringe_store(antennas, scans * 2, [1] * 6 + [1, 1, 1, 0, 0, 0],
                          delays=[0.0] * 6 + [0.0, 100.0, -80.0, 0.0, 0.0, 0.0])
    store["SNR"][:, 0, 6] = 800.0                                   # BB on scan 1: the fringe finder
    _FakeCalTables.stores = {str(main): store}
    meta = ObsMetadata.__new__(ObsMetadata)
    meta.scans = [Scan(scan_number=n, source="CAL", antennas=["AA", "BB"]) for n in scans]

    def fake_fringefit(project_code, params, gaintable, *, field="", callib=False):
        retry.mkdir()
        _FakeCalTables.stores[str(retry)] = _fringe_store([1, 1, 1], [4, 5, 6], [0, 0, 0])

    monkeypatch.setattr(ops, "_fringefit", fake_fringefit)
    assert ops._retry_weak_antennas("X", {"caltable": str(main), "minsnr": 5.0}, [], meta, field="CAL",
                                    callib=False, minsnr=3.0, keep_fraction=0.75, max_delay_step=2.0) == []
    solved = ~_FakeCalTables.stores[str(main)]["FLAG"].reshape(-1, 12).all(axis=0)
    assert list(solved) == [1] * 6 + [1, 0, 0, 0, 0, 0] and 800.0 >= RELIABLE_FRINGE_SNR


def test_a_fully_flagged_table_stops_the_step(monkeypatch):
    """A solve whose every solution is flagged must fail where it happened, not when the next solve finds no data."""
    from vlbipy.errors import StepError
    from vlbipy.models import CalTable
    from vlbipy.namespaces import require_solutions, solved_fraction
    from vlbipy.solvers import msio

    class Table:
        def __init__(self, flags):
            self.flags = np.asarray(flags, bool)

        def colnames(self):
            return ["FLAG"]

        def nrows(self):
            return len(self.flags)

        def getcol(self, name):
            return self.flags

        def close(self):
            pass

    tables = {"all.bpass": Table([[True, True], [True, True]]), "some.bpass": Table([[True, False], [True, True]])}
    monkeypatch.setattr(msio, "open_table", lambda path, **kw: tables[str(path)])
    assert solved_fraction("some.bpass") == 0.25
    require_solutions(CalTable(cal_type="bpass", path="some.bpass"), "bandpass", "X")
    with pytest.raises(StepError, match="every solution in all.bpass is flagged"):
        require_solutions(CalTable(cal_type="bpass", path="all.bpass"), "bandpass", "X")
    monkeypatch.setattr(msio, "open_table", lambda path, **kw: (_ for _ in ()).throw(OSError("missing")))
    assert solved_fraction("gone.bpass") is None
    require_solutions(CalTable(cal_type="bpass", path="gone.bpass"), "bandpass", "X")   # unknown is not empty


# -- casa.py review fixes ----------------------------------------------------------------------------------------

def _small_meta(n_subbands=2, antennas=("AA", "BB", "CC")):
    """Two-hand (RR, LL) metadata: ``antennas`` all observing one 60 s scan of CAL, 4 channels per subband."""
    from vlbipy.models import Antenna, FreqSetup, Scan, Stokes
    scan = Scan(scan_number=1, source="CAL", time_start=5.0e9, time_end=5.0e9 + 60.0, integration_time=2.0,
                antennas=list(antennas))
    return ObsMetadata(project_code="rv", antennas={a: Antenna(name=a, observed=True) for a in antennas},
                       scans=[scan], source_names=["CAL"], source_ids={"CAL": 0},
                       time_range=(scan.time_start, scan.time_end),
                       freq_setup=FreqSetup(ref_freq=5.0e9, n_subbands=n_subbands, n_channels=4, channel_width=1e6,
                                            polarizations=[Stokes.RR, Stokes.LL]))


class _FakeSpwMs:
    """``casatools.ms`` stand-in: ``rows[spw]`` is returned whole by ``getdata``; ``msselect`` fails on ``empty``."""

    def __init__(self, rows, empty=()):
        self.rows, self.empty, self.spw = rows, set(empty), 0

    def open(self, path, nomodify=True):
        return True

    def selectinit(self, datadescid=0):
        self.spw = datadescid
        return True

    def msselect(self, selection):
        if self.spw in self.empty:
            raise RuntimeError("selection is empty")
        return True

    def getdata(self, items):
        return {k: np.asarray(v).copy() for k, v in self.rows.get(self.spw, {}).items()}

    def reset(self):
        pass

    def close(self):
        pass


def _data_ops(tool):
    from types import SimpleNamespace
    from vlbipy.backends.casa import CasaDataOps
    ops = CasaDataOps.__new__(CasaDataOps)
    ops._backend = SimpleNamespace(tools=SimpleNamespace(ms=lambda: tool), ms_path=lambda code: f"/nowhere/{code}.ms")
    return ops


def _two_rows(first_value):
    """Two AA-BB rows at the same time: the first holds ``first_value`` everywhere, the second 2+0j."""
    data = np.ones((2, 4, 2), dtype=complex) * 2.0
    data[:, :, 0] = first_value
    return {"corrected_data": data, "data": data, "flag": np.zeros(data.shape, bool),
            "antenna1": np.array([0, 0]), "antenna2": np.array([1, 1]), "time": np.array([5.0e9 + 1] * 2),
            "scan_number": np.array([1, 1]), "uvw": np.ones((3, 2)), "flag_row": np.zeros(2, bool),
            "field_id": np.array([0, 0])}


def test_spectrum_skips_a_subband_without_a_selection_and_ignores_zero_filled_rows():
    ops = _data_ops(_FakeSpwMs({1: _two_rows(0.0)}, empty={0}))
    result = ops.read_spectrum("rv", refant="AA", metadata=_small_meta())
    spectrum = result["spectra"]["BB"]
    assert np.all(np.isnan(spectrum[0])) and np.allclose(spectrum[1], 2.0)


def test_timeseries_and_subband_phases_survive_a_null_selection_and_drop_zeros():
    meta = _small_meta()
    ops = _data_ops(_FakeSpwMs({1: _two_rows(0.0)}, empty={0}))
    series = ops.read_timeseries("rv", refant="AA", metadata=meta)["baselines"]["AA-BB"]
    assert np.nanmax(np.abs(series)) == pytest.approx(2.0)
    phases = ops.read_subband_phases("rv", fields=["CAL"], refant="AA", metadata=meta)["phases"]["BB"]
    assert np.isnan(phases[0, 0]).all() and np.allclose(phases[0, 1], 0.0)
    autocorr = ops.read_autocorr_spectrum("rv", metadata=meta)       # no row is an autocorrelation: nothing, no error
    assert autocorr["antennas"] == ["AA"]


def test_total_visibility_counts_only_recorded_visibilities():
    ops = _data_ops(_FakeSpwMs({1: _two_rows(0.0)}, empty={0}))
    source = ops.read_total_visibility("rv", metadata=_small_meta())["sources"]["CAL"]
    assert source["n_vis"][0] == 8                   # 2 hands x 4 channels of the one recorded row
    assert source["vis_sum"][0] / source["n_vis"][0] == pytest.approx(2.0)


def test_uv_coverage_keeps_an_antenna_flagged_in_the_first_subband_once():
    rows0, rows1 = _two_rows(1.0), _two_rows(1.0)
    rows0["flag"][:] = True                          # BB has nothing in subband 0
    rows1["time"] = np.array([5.0e9 + 1, 5.0e9 + 3])
    rows0["time"] = rows1["time"].copy()
    ops = _data_ops(_FakeSpwMs({0: rows0, 1: rows1}))
    fields = ops.read_uv_coverage("rv", metadata=_small_meta())["fields"]
    assert len(fields["CAL"]["u"]) == 2              # both integrations, once each
    rows0["flag"][:] = False                         # now both subbands hold them: still one point per row
    assert len(_data_ops(_FakeSpwMs({0: rows0, 1: rows1})).read_uv_coverage(
        "rv", metadata=_small_meta())["fields"]["CAL"]["u"]) == 2


def test_channel_average_masks_what_it_is_told():
    from vlbipy.backends.casa import _channel_average
    values = np.array([[[1.0, 0.0], [3.0, 0.0]]])        # (1 pol, 2 chan, 2 rows)
    flags = np.zeros(values.shape, bool) | (values == 0)
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):      # the all-masked row
        averaged = _channel_average(values, flags, [0])
    assert averaged[0, 0] == 2.0 and np.isnan(averaged[1, 0])


def _record_warnings(monkeypatch) -> list:
    """Replace the casa backend's warning collector with one that records the messages; return them."""
    from types import SimpleNamespace
    from vlbipy.backends import casa
    messages = []
    monkeypatch.setattr(casa, "warnings", SimpleNamespace(warn=messages.append))
    return messages


class _FakeWritableTable(_FakeCalTables):
    def flush(self):
        pass


def test_emerlin_normalisation_keeps_a_priori_where_the_reference_is_flagged(tmp_path, monkeypatch):
    from vlbipy.backends.casa import CasaCalibrationOps
    path = tmp_path / "X.emgain"
    gains = np.array([[[2.0, 4.0, 8.0]], [[2.0, 4.0, 8.0]]], dtype=complex)    # (2 pol, 1 chan, 3 rows)
    flags = np.zeros(gains.shape, bool)
    flags[1, 0, 0] = True                                                        # the reference, pol 1
    _FakeCalTables.stores = {str(path): {"ANTENNA1": np.array([0, 1, 2]), "CPARAM": gains, "FLAG": flags,
                                         "SPECTRAL_WINDOW_ID": np.zeros(3, int), "TIME": np.zeros(3)}}
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(_FakeWritableTable)})()})()
    monkeypatch.setattr(ops, "_table_antenna_names", lambda p: ["JB", "DA", "KN"])
    messages = _record_warnings(monkeypatch)
    ops._normalise_emerlin_table(path, ["DA", "KN"], "JB")
    assert len(messages) == 1 and "2 outstation cell" in messages[0]
    store = _FakeCalTables.stores[str(path)]
    assert np.allclose(store["CPARAM"][0, 0], [1.0, 2.0, 4.0])                 # pol 0 referenced to JB
    assert np.allclose(store["CPARAM"][1, 0, 1:], 1.0) and not store["FLAG"][:, :, 1:].any()


def test_smooth_refuses_a_complex_table(tmp_path):
    from vlbipy.backends.casa import CasaCalibrationOps
    path = tmp_path / "X.g"
    path.mkdir()
    _FakeCalTables.stores = {str(path): {"CPARAM": np.ones((2, 1, 3), complex), "FLAG": np.zeros((2, 1, 3), bool)}}
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(_FakeWritableTable)})()})()
    with pytest.raises(BackendError, match="complex"):
        ops.smooth("X", CalTable(cal_type="g", path=str(path)))
    assert np.all(_FakeCalTables.stores[str(path)]["CPARAM"] == 1.0)


def test_rebase_names_a_missing_reference_antenna(tmp_path):
    from vlbipy.backends.casa import CasaCalibrationOps
    main = tmp_path / "X.mbd"
    _FakeCalTables.stores = {str(main / "ANTENNA"): {"NAME": np.array(["AA", "BB"])}}
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(_FakeWritableTable)})()})()
    with pytest.raises(BackendError, match="'ZZ'"):
        ops._rebase_and_append(main, tmp_path / "X.stage", None, "ZZ", ["BB"])


def test_timerange_keeps_tenths_of_a_second():
    from vlbipy.backends.casa import CasaCalibrationOps
    start = 5.0e9 + 12.5
    text = CasaCalibrationOps._timerange(start, start + 30.25)
    assert text.split("~")[0].endswith(":32.5") and text.split("~")[1].endswith(":02.8")


def test_apply_corrects_each_listed_field_with_its_own_chain(tmp_path):
    from types import SimpleNamespace
    from vlbipy.backends.casa import CasaCalibrationOps
    calls = []
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = SimpleNamespace(ms_path=lambda code: tmp_path / f"{code}.ms",
                                   tasks=SimpleNamespace(applycal=lambda **kw: calls.append(kw)))
    common, selfcal = tmp_path / "X.mbd", tmp_path / "X.selfcal"
    common.mkdir(), selfcal.mkdir()
    tables = [CalTable(cal_type="mbd", path=str(common)),
              CalTable(cal_type="selfcal", path=str(selfcal), field="PC", gainfield="PC", apply_to="PC")]
    ops.apply("X", "FF,PC", tables)
    assert [c["field"] for c in calls] == ["FF", "PC"]
    assert calls[0]["gaintable"] == [str(common)] and calls[1]["gaintable"] == [str(common), str(selfcal)]


def test_solve_priors_leave_out_a_table_that_covers_only_some_solve_fields(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from vlbipy.backends.casa import CasaCalibrationOps
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = SimpleNamespace(work_dir=tmp_path)
    tables = [CalTable(cal_type="mbd", path="X.mbd"),
              CalTable(cal_type="selfcal", path="X.selfcal", field="PC", gainfield="PC", apply_to="PC")]
    messages = _record_warnings(monkeypatch)
    params = ops._prior_callib("X", tables, tmp_path / "X.bpass", field="FF,PC")
    assert len(messages) == 1 and "selfcal" in messages[0]
    assert params["gaintable"] == ["X.mbd"]
    assert ops._prior_callib("X", tables, tmp_path / "X.bpass", field="PC")["gaintable"] == ["X.mbd", "X.selfcal"]


def test_snr_table_with_three_parameters_per_hand_reads_two_hands(tmp_path):
    from vlbipy.backends.casa import CasaCalibrationOps
    path = tmp_path / "X.snr"
    snr = np.zeros((6, 1, 2))
    snr[0:3, 0, 1], snr[3:6, 0, 1] = 7.0, 9.0                # BB: 7 in RR, 9 in LL; AA is the reference
    _FakeCalTables.stores = {str(path): {"TIME": np.array([5.0e9 + 30] * 2), "ANTENNA1": np.array([0, 1]),
                                         "ANTENNA2": np.array([0, 0]), "SNR": snr,
                                         "FLAG": np.zeros((6, 1, 2), bool)},
                             str(path / "ANTENNA"): {"NAME": np.array(["AA", "BB"])}}
    ops = CasaCalibrationOps.__new__(CasaCalibrationOps)
    ops._backend = type("B", (), {"tools": type("T", (), {"table": staticmethod(_FakeWritableTable)})()})()
    survey = ops._read_snr_table(path, _small_meta(antennas=("AA", "BB")), "AA", 0.8, "")
    assert sorted(survey.snr) == ["LL", "RR"]
    assert survey.snr["RR"][0][1] == 7.0 and survey.snr["LL"][0][1] == 9.0


def test_quack_masks_a_resolved_antenna_only_on_its_own_baselines(monkeypatch):
    """A0 slews 30 s, A1 10 s: once A0 is resolved, A1 is still measured on the baselines without A0."""
    from vlbipy.backends.casa import CasaFlagOps
    rng = np.random.default_rng(3)
    offsets = np.arange(0.0, 120.0, 2.0)
    series = {}
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        amps = 1.0 + 0.01 * rng.standard_normal(offsets.size)
        slew = max(30.0 if 0 in (a, b) else 0.0, 10.0 if 1 in (a, b) else 0.0)
        amps[offsets < slew] = 0.2
        series[(0, a, b)] = (offsets.copy(), amps)
    meta = _small_meta(antennas=("A0", "A1", "A2", "A3"))
    ops = CasaFlagOps.__new__(CasaFlagOps)
    monkeypatch.setattr(ops, "_quack_series", lambda *args, **kwargs: series)
    result = ops.measure_quack("rv", field="CAL", metadata=meta)
    assert result["per_antenna"] == {"A0": pytest.approx(30.0), "A1": pytest.approx(10.0)}
