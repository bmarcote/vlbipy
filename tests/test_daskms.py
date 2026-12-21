"""Tests for the dask-ms backend: the native import, the CASA lock and a run without CASA."""
from __future__ import annotations

import pytest

from vlbipy.backends.dask_ms import DaskMsBackend

PROJECT = "ee01"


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
assert not {"daskms", "dask", "xarray", "zarr"} & set(sys.modules)         # nor the library the backend is named after
"""


def test_the_backend_works_with_no_casa_installed(tmp_path):
    """Metadata, subband participation, the solve window's rows, a split and a reset, with casatools, casatasks
    and casacore impossible to import, and without importing dask-ms."""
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
