"""Pytest configuration: make the src-layout package importable and quiet logs."""
import pathlib
import sys

import pytest

_SRC = pathlib.Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vlbipy.logging_utils import configure_logging  # noqa: E402

# Keep test output readable: only show warnings and above.
configure_logging("WARNING")


@pytest.fixture(autouse=True)
def _private_memory_ledger(tmp_path_factory, monkeypatch):
    """Every test has a memory record of its own: a vlbipy run on the same machine is in the real one, and a
    test's scheduler would defer to it (a memory-guard test then saw no stop while a campaign ran)."""
    from vlbipy import memory_ledger
    runtime = tmp_path_factory.mktemp("runtime")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    memory_ledger._reset_for_tests()
    # Nor do the stalls of this machine's cgroup (a run swapping at its limit) hold a test's jobs back.
    from vlbipy.solvers import workers
    monkeypatch.setattr(workers, "memory_pressure", lambda: None)
    yield


@pytest.fixture(autouse=True)
def _casa_log_path_restored():
    """A CASA backend a test builds exports its log path to the processes it starts (``VLBIPY_CASA_LOG``);
    that must not reach the workers of later tests."""
    import os
    saved = os.environ.get("VLBIPY_CASA_LOG")
    yield
    if saved is None:
        os.environ.pop("VLBIPY_CASA_LOG", None)
    else:
        os.environ["VLBIPY_CASA_LOG"] = saved


@pytest.fixture(autouse=True)
def _default_table_engine():
    """Every test starts and ends with no backend-chosen table engine (building a backend sets one for the process
    and its workers)."""
    import os
    from vlbipy.solvers.msio import DEFAULT_ENGINE_ENV
    os.environ.pop(DEFAULT_ENGINE_ENV, None)
    yield
    os.environ.pop(DEFAULT_ENGINE_ENV, None)


@pytest.fixture(autouse=True)
def _no_archive_network(monkeypatch):
    """Tests never reach the archives: an http(s) fetch the code under test tries fails as if offline (local
    ``file://`` URLs still work; tests that exercise a download monkeypatch these themselves)."""
    from vlbipy import tools

    def offline(function):
        def guarded(url, *args, **kwargs):
            if str(url).startswith(("http://", "https://")):
                raise OSError("network disabled in the tests")
            return function(url, *args, **kwargs)
        return guarded

    monkeypatch.setattr(tools, "download_file", offline(tools.download_file))
    monkeypatch.setattr(tools, "fetch_url_text", offline(tools.fetch_url_text))
