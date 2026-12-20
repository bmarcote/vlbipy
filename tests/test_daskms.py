"""Tests for the dask-ms backend (zarr store metadata/data access).

Builds a small synthetic dask-ms zarr store directly (no measurement set and no
casacore needed) and exercises DaskMsBackend reads plus the import_data
namespace early-skip for already-imported projects.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

daskms = pytest.importorskip("daskms")
import dask  # noqa: E402
import dask.array as da  # noqa: E402
from daskms import Dataset  # noqa: E402
from daskms.experimental.zarr import xds_to_zarr  # noqa: E402

from vlbipy import load_config  # noqa: E402
from vlbipy.backends.dask_ms import DaskMsBackend, _zero_pad_cells  # noqa: E402
from vlbipy.errors import BackendError  # noqa: E402
from vlbipy.models import Stokes  # noqa: E402
from vlbipy.observation import Observation  # noqa: E402

PROJECT = "ee01"
T0 = 5.0e9  # MJD seconds


def _var(array, dims=("row",)):
    array = np.asarray(array)
    return (dims[:array.ndim], da.from_array(array, chunks=array.shape))


@pytest.fixture
def store(tmp_path):
    """Write a synthetic dask-ms zarr store: 2 main partitions + subtables."""
    path = tmp_path / f"{PROJECT}.zarr"
    writes = []
    subtables = {
        "ANTENNA": Dataset({"NAME": _var(["EF", "WB", "JB"]),
                            "STATION": _var(["EFLSBERG", "WSTRBORK", "JODRELL"]),
                            "DISH_DIAMETER": _var([100.0, 25.0, 76.0]),
                            "POSITION": _var(np.arange(9.0).reshape(3, 3), ("row", "xyz"))}),
        # UNOBSERVED is scheduled in the FIELD table but has no data (no main partition):
        # metadata must exclude it.
        "FIELD": Dataset({"NAME": _var(["3C345", "J1848+3219", "UNOBSERVED"]),
                          "PHASE_DIR": _var(np.deg2rad([[[250.745, 39.81]], [[282.0, 32.3]],
                                                        [[10.0, 5.0]]]),
                                            ("row", "poly", "radec"))}),
        "SPECTRAL_WINDOW": Dataset({"CHAN_FREQ": _var(np.array([[4.9e9, 4.902e9], [4.916e9, 4.918e9]]),
                                                      ("row", "chan")),
                                    "CHAN_WIDTH": _var(np.full((2, 2), 2e6), ("row", "chan")),
                                    "TOTAL_BANDWIDTH": _var([16e6, 16e6])}),
        "POLARIZATION": Dataset({"CORR_TYPE": _var(np.array([[int(Stokes.RR), int(Stokes.LL)]]),
                                                   ("row", "corr"))}),
        "OBSERVATION": Dataset({"TIME_RANGE": _var(np.array([[T0, T0 + 3600.0]]), ("row", "range"))}),
    }
    for name, dataset in subtables.items():
        writes.append(xds_to_zarr([dataset], f"{path}::{name}"))
    # Main table: field 0 observed by all three antennas (scan 1), field 1 by EF-WB only (scan 2).
    main = [
        Dataset({"SCAN_NUMBER": _var([1, 1, 1]), "TIME": _var([T0, T0 + 10, T0 + 20]),
                 "ANTENNA1": _var([0, 0, 1]), "ANTENNA2": _var([1, 2, 2]),
                 "DATA": _var(np.ones((3, 2, 2), dtype=np.complex64), ("row", "chan", "corr"))},
                attrs={"FIELD_ID": 0, "DATA_DESC_ID": 0}),
        Dataset({"SCAN_NUMBER": _var([2, 2]), "TIME": _var([T0 + 100, T0 + 130]),
                 "ANTENNA1": _var([0, 0]), "ANTENNA2": _var([1, 1]),
                 "DATA": _var(np.ones((2, 2, 2), dtype=np.complex64), ("row", "chan", "corr"))},
                attrs={"FIELD_ID": 1, "DATA_DESC_ID": 0}),
    ]
    writes.append(xds_to_zarr(main, str(path)))
    dask.compute(*writes)
    return tmp_path


def test_is_imported(store):
    backend = DaskMsBackend(work_dir=str(store))
    assert backend.data.is_imported(PROJECT)
    assert not backend.data.is_imported("other")


def test_get_data_lazy(store):
    backend = DaskMsBackend(work_dir=str(store))
    datasets = backend.data.datasets(PROJECT)
    assert len(datasets) == 2
    assert isinstance(datasets[0].DATA.data, da.Array)  # lazy, not materialized
    assert datasets[0].DATA.shape == (3, 2, 2)
    with pytest.raises(BackendError, match="not found"):
        backend.data.datasets("missing")


def test_get_metadata_from_store(store):
    backend = DaskMsBackend(work_dir=str(store))
    meta = backend.data.get_metadata(PROJECT, [], "EVN")
    assert list(meta.antennas) == ["EF", "WB", "JB"]
    assert meta.antennas["EF"].diameter == 100.0
    assert meta.antennas["EF"].observed and meta.antennas["WB"].observed
    assert meta.antennas["JB"].observed  # participates in scan 1
    # Only sources with data: UNOBSERVED sits in the FIELD table but has no rows.
    assert meta.source_names == ["3C345", "J1848+3219"]
    assert "UNOBSERVED" not in meta.source_coords
    assert meta.source_coords["3C345"][0] == pytest.approx(250.745)
    assert meta.source_coords["3C345"][1] == pytest.approx(39.81)
    assert meta.freq_setup.n_subbands == 2 and meta.freq_setup.n_channels == 2
    assert meta.freq_setup.total_bandwidth == pytest.approx(32e6)
    assert meta.freq_setup.polarizations == [Stokes.RR, Stokes.LL]
    assert meta.obs_date == (dt.datetime(1858, 11, 17) + dt.timedelta(seconds=T0)).date()
    assert len(meta.scans) == 2
    scan1, scan2 = meta.scans
    assert scan1.source == "3C345" and scan1.antennas == ["EF", "JB", "WB"]
    assert scan2.source == "J1848+3219" and scan2.antennas == ["EF", "WB"]
    assert scan2.duration_sec == pytest.approx(30.0)


def test_listobs(store, tmp_path):
    backend = DaskMsBackend(work_dir=str(store))
    listing = backend.data.listobs(PROJECT)
    assert listing["scan_1"]["source"] == "3C345"
    outfile = tmp_path / "listing.txt"
    backend.data.listobs(PROJECT, listfile=str(outfile))
    assert "3C345" in outfile.read_text()


def test_zero_pad_cells():
    """Variable-shape rows (GAIN_CURVE.GAIN style) are stacked zero-padded to the max shape."""
    cells = [np.ones((1, 2)), np.full((3, 2), 2.0), None]
    out = _zero_pad_cells(cells, np.float32)
    assert out.shape == (3, 3, 2) and out.dtype == np.float32
    assert out[0, 0].tolist() == [1.0, 1.0] and out[0, 1:].sum() == 0  # padded with zeros
    assert out[1].tolist() == [[2.0, 2.0]] * 3                          # full row kept as-is
    assert out[2].sum() == 0                                            # undefined row -> zeros
    with pytest.raises(ValueError, match="no readable cells"):
        _zero_pad_cells([None, None], np.float32)


def test_import_namespace_skips_when_store_exists(store):
    """A fresh Observation over an existing store must not search/download raw files."""
    cfg = load_config({"global": {"work_dir": str(store), "backend": "dask-ms"}})
    obs = Observation(PROJECT, cfg)
    meta = obs.import_data()  # no FITS-IDI files anywhere: must skip straight to metadata
    assert meta.source_names == ["3C345", "J1848+3219"]
    assert obs.data[0].DATA.shape == (3, 2, 2)
    assert obs.state.status("import_data") == "done"


def test_casa_tasks_get_a_deferred_calibration_written_before_reading_it(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vlbipy.backends.dask_ms import NativeFlagTasks
    from vlbipy.solvers import corrected
    ms, plain = tmp_path / "deferred.ms", tmp_path / "plain.ms"
    (ms / corrected.RECORD_DIR).mkdir(parents=True)
    plain.mkdir()
    calls = []
    monkeypatch.setattr(corrected, "write_pending", lambda vis, *a, **k: calls.append("write") or [])
    monkeypatch.setattr(corrected, "forget", lambda vis: calls.append("forget"))
    monkeypatch.setattr(corrected, "record_external", lambda vis, fields, label: calls.append(f"external:{label}"))
    monkeypatch.setattr(corrected, "load_record", lambda vis: {"fields": {0: {}}, "written": {}})
    tasks = SimpleNamespace(**{name: (lambda name: lambda **kw: calls.append(name))(name)
                               for name in ("tclean", "flagmanager", "plotms", "clearcal", "applycal", "split")})
    wrapped = NativeFlagTasks(tasks)

    def run(task, vis=ms, **kwargs):
        calls.clear()
        getattr(wrapped, task)(vis=str(vis), **kwargs)
        return list(calls)

    assert run("tclean") == ["write", "tclean"]                       # tclean reads the corrected data
    assert run("split", datacolumn="data") == ["split"]
    assert run("split", datacolumn="corrected") == ["write", "split"]
    assert run("flagmanager", mode="save") == ["flagmanager"]
    assert run("plotms") == ["plotms"] and run("plotms", ydatacolumn="corrected") == ["write", "plotms"]
    import vlbipy.solvers.clearcal as native_clearcal
    monkeypatch.setattr(native_clearcal, "clearcal", lambda vis, addmodel=False: calls.append(f"native:{addmodel}"))
    assert run("clearcal") == ["native:False"]                         # a whole-MS clearcal runs natively
    assert run("clearcal", addmodel=True) == ["native:True"]
    assert run("clearcal", field="3C286") == ["clearcal", "forget"]     # a selection goes to CASA
    monkeypatch.setattr(native_clearcal, "has_virtual_model", lambda vis: True)
    assert run("clearcal") == ["clearcal", "forget"]                    # so does a virtual model CASA must clear
    assert run("applycal") == ["write", "applycal", "external:casa"]
    assert run("tclean", vis=plain) == ["tclean"]                     # no record: nothing deferred there


def test_import_data_uses_the_native_fitsidi_import(tmp_path, monkeypatch):
    """mms import goes to solvers.idi_import, not to CASA's importfitsidi."""
    from pathlib import Path

    backend = DaskMsBackend(work_dir=str(tmp_path))
    files = [str(tmp_path / f"{PROJECT}_{i}.IDI") for i in range(2)]
    for name in files:
        Path(name).write_bytes(b"idi")
    calls = {}

    def fake_import(idi_files, mms, **kwargs):
        calls.update(files=list(idi_files), mms=str(mms), kwargs=kwargs)
        Path(str(mms)).mkdir(parents=True)
        return {"rows": 0, "parts": 0, "scans": 0, "seconds": 0.0, "phase_centres": {}}

    monkeypatch.setattr("vlbipy.solvers.idi_import.import_fitsidi", fake_import)
    backend.data.import_data(PROJECT, [], files=files, scan_gap=20)
    assert calls["files"] == files
    assert calls["mms"] == str(tmp_path / f"{PROJECT}.mms")
    assert calls["kwargs"]["scan_gap"] == 20.0


def test_import_data_falls_back_to_casa_when_native_cannot(tmp_path, monkeypatch):
    """A FITS-IDI file the native importer rejects goes through the CASA path (with a warning)."""
    from pathlib import Path

    from vlbipy.backends.casa import CasaDataOps

    backend = DaskMsBackend(work_dir=str(tmp_path))
    files = [str(tmp_path / f"{PROJECT}_1.IDI")]
    Path(files[0]).write_bytes(b"idi")
    monkeypatch.setattr("vlbipy.solvers.idi_import.import_fitsidi",
                        lambda *a, **k: (_ for _ in ()).throw(NotImplementedError("DIFX")))
    calls = []
    monkeypatch.setattr(CasaDataOps, "import_data",
                        lambda self, code, names, **kw: calls.append((code, kw)))
    backend.data.import_data(PROJECT, [], files=files)
    assert calls[0][0] == PROJECT
    assert not (tmp_path / f"{PROJECT}.mms").exists()


def test_import_data_existing_mms_skips(tmp_path, monkeypatch):
    """An existing <code>.mms is not re-imported (the CASA path handles the skip)."""
    from vlbipy.backends.casa import CasaDataOps

    calls = []
    monkeypatch.setattr("vlbipy.solvers.idi_import.import_fitsidi",
                        lambda *a, **k: calls.append("native"))
    backend = DaskMsBackend(work_dir=str(tmp_path))
    (tmp_path / f"{PROJECT}.mms").mkdir()
    (tmp_path / f"{PROJECT}.mms" / "table.dat").write_bytes(b"")     # a finished table
    monkeypatch.setattr(CasaDataOps, "import_data",
                        lambda self, code, names, **kw: calls.append("casa"))
    backend.data.import_data(PROJECT, [], files=[str(tmp_path / "x.IDI")])
    assert calls == ["casa"]           # the existing-MMS skip lives in the CASA path


def test_killed_import_is_not_taken_for_a_finished_one(tmp_path, monkeypatch):
    """A Multi-MS whose import was killed (SIGKILL, out of memory: no clean-up ran) has parts but no root
    table.dat: it is not imported, and the next import removes it and imports again."""
    from pathlib import Path

    partial = tmp_path / f"{PROJECT}.mms"
    (partial / "SUBMSS" / f"{PROJECT}.mms.0000.ms").mkdir(parents=True)
    (partial / "SUBMSS" / f"{PROJECT}.mms.0000.ms" / "table.dat").write_bytes(b"")
    backend = DaskMsBackend(work_dir=str(tmp_path))
    assert not backend.data.is_imported(PROJECT)

    files = [str(tmp_path / f"{PROJECT}_1.IDI")]
    Path(files[0]).write_bytes(b"idi")
    calls = []

    def fake_import(idi_files, mms, **kwargs):
        calls.append(Path(mms).exists())
        Path(mms).mkdir()
        (Path(mms) / "table.dat").write_bytes(b"")
        return {"rows": 0, "parts": 0, "scans": 0, "seconds": 0.0, "phase_centres": {}}

    monkeypatch.setattr("vlbipy.solvers.idi_import.import_fitsidi", fake_import)
    backend.data.import_data(PROJECT, [], files=files)
    assert calls == [False]                         # the partial MMS was removed before importing
    assert backend.data.is_imported(PROJECT)


def test_native_imports_of_a_campaign_run_one_at_a_time(tmp_path, monkeypatch):
    """Parallel epochs (threads) convert their FITS-IDI files one project at a time."""
    import threading
    import time
    from pathlib import Path

    running, peak, lock = [0], [0], threading.Lock()

    def fake_import(idi_files, mms, **kwargs):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.2)
        Path(mms).mkdir()
        (Path(mms) / "table.dat").write_bytes(b"")
        with lock:
            running[0] -= 1
        return {"rows": 0, "parts": 0, "scans": 0, "seconds": 0.0, "phase_centres": {}}

    monkeypatch.setattr("vlbipy.solvers.idi_import.import_fitsidi", fake_import)
    threads = []
    for code in ("EPA", "EPB", "EPC"):
        work = tmp_path / code
        work.mkdir()
        (work / f"{code}_1.IDI").write_bytes(b"idi")
        backend = DaskMsBackend(work_dir=str(work))
        threads.append(threading.Thread(target=backend.data.import_data,
                                        args=(code, []), kwargs={"files": [str(work / f"{code}_1.IDI")]}))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1


def test_casa_tasks_never_run_in_two_threads_at_once():
    """casatasks is not thread-safe: the projects of a campaign (threads of one process) take turns calling it,
    and a wrapper that calls a task again in the same thread does not block."""
    import threading
    import time

    from types import SimpleNamespace

    from vlbipy.backends.casa import CASA_LOCK, SerialTasks

    state = {"running": 0, "peak": 0}
    guard = threading.Lock()

    def slow(**kwargs):
        with guard:
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
        time.sleep(0.05)
        with guard:
            state["running"] -= 1
        return kwargs.get("vis")

    tasks = SerialTasks(SimpleNamespace(clearcal=slow, casalog="log"))
    threads = [threading.Thread(target=tasks.clearcal, kwargs={"vis": f"p{i}.ms"}) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert state["peak"] == 1
    assert tasks.casalog == "log"                                       # not a task: passed through
    with CASA_LOCK:
        assert tasks.clearcal(vis="nested.ms") == "nested.ms"           # re-entrant in one thread


def test_native_tables_are_the_default_only_under_the_dask_ms_backend(tmp_path, monkeypatch):
    pytest.importorskip("casatasks")
    from vlbipy.backends.casa import CasaBackend
    from vlbipy.solvers import msio
    monkeypatch.delenv(msio.ENGINE_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    assert msio.table_engine() == msio.compiled_engine()             # no backend: casacore / casatools
    DaskMsBackend(str(tmp_path))
    assert msio.table_engine() == "native"
    CasaBackend(str(tmp_path))
    assert msio.table_engine() == msio.compiled_engine()
    monkeypatch.setenv(msio.ENGINE_ENV, "native")                     # the explicit choice wins
    assert msio.table_engine() == "native"


_WITHOUT_CASA = """
import sys
class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("casatools", "casatasks", "casacore"):
            raise ImportError(f"{name} is blocked")
sys.meta_path.insert(0, Blocked())
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from pathlib import Path
import numpy as np
from test_emerlin_solve import NANT, make_ms
from vlbipy.backends.dask_ms import DaskMsBackend
from vlbipy.errors import BackendError
from vlbipy.solvers.apply import load_caltable
from vlbipy.solvers.reset import remove_columns
work = Path(sys.argv[3])
ms = make_ms(work / "sim.ms")
backend = DaskMsBackend(str(work))
backend.register_ms("sim", ms)
names = [f"A{i}" for i in range(NANT)]
meta = backend.data.get_metadata("sim", [], "EVN")
assert list(meta.antennas) == names and len(meta.scans) == 1
assert backend.data.get_subband_participation("sim", names) == {name: (0,) for name in names}
times, good = backend.calibrate._usable_rows("sim", 1, 0, [1, 2])
assert times.size and np.all(good == 1.0)
assert np.all(np.diff(np.unique(times)) > 0) and times.size == 2 * np.unique(times).size
whole = backend.flag.summary("sim", exclude_apriori=False)
assert backend.flag.summary("sim", where="SCAN_NUMBER == 1", exclude_apriori=False) == whole and whole["observable"]
assert backend.flag.summary("sim", where="SCAN_NUMBER == 2", exclude_apriori=False)["observable"] == 0
(main,) = backend.data.datasets("sim")
assert main.DATA.data.compute().shape[0] == main.sizes["row"]
from vlbipy.casacore_format.table import Table
split = backend.export.ms("sim", "CAL", datacolumn="data", chanbin=4, timebin="4s")
with Table(split) as table:
    assert table.nrows() and table.getcol("DATA").shape[1] == 8
try:
    import difmapy                                           # optional: self-calibration and imaging
except ImportError:
    difmapy = None
if difmapy is not None:
    from vlbipy.backends.difmap import load
    with Table(split, readonly=False) as table:              # the simulated baselines have no length
        table.putcol("UVW", np.random.default_rng(1).normal(0, 1e6, (table.nrows(), 3)))
    obs = load(str(split), average_channels=True)
    info = obs.savecaltable("selfcal.G", outformat="CASA", ms=str(ms), quiet=False, verbose=False)
    gains = load_caltable(str(work / "selfcal.G"))
    assert info["nrows"] == len(gains.time) and len(obs.antennas) == NANT
with Table(ms, readonly=False) as table:
    table.add_column_like("CORRECTED_DATA", "DATA")
assert remove_columns(ms, ["CORRECTED_DATA"]) == ["CORRECTED_DATA"]
try:
    backend.tasks.listobs(vis=str(ms))                       # no native version: asks for CASA, and says so
except BackendError as exc:
    assert "casatasks" in str(exc)
else:
    raise AssertionError("listobs ran without CASA")
assert not {"casatools", "casatasks", "casacore"} & set(sys.modules)
"""


def test_the_backend_works_with_no_casa_installed(tmp_path):
    """Metadata, subband participation, the solve window's rows, lazy data and a reset, with casatools, casatasks
    and casacore impossible to import."""
    import subprocess
    import sys
    from pathlib import Path

    import vlbipy
    script = tmp_path / "without_casa.py"
    script.write_text(_WITHOUT_CASA)
    run = subprocess.run([sys.executable, str(script), str(Path(vlbipy.__file__).parents[1]),
                          str(Path(__file__).parent), str(tmp_path)], cwd=tmp_path, capture_output=True, text=True,
                         timeout=300)
    assert run.returncode == 0, run.stderr[-3000:]
    assert not list(tmp_path.rglob("casa-*.log"))
