"""``CalibrateNamespace.verify_solutions``: gaps in a delay table against the subbands an antenna recorded."""
from __future__ import annotations

from types import SimpleNamespace

from vlbipy.models import CalTable
from vlbipy.namespaces import CalibrateNamespace


class _Calibrate:
    def __init__(self, tables):
        self._tables = tables

    def solution_coverage(self, code, table, metadata):
        return self._tables[table.cal_type]


def _namespace(tmp_path, completed, coverage):
    (tmp_path / "X.scalar_bp").mkdir(exist_ok=True)
    backend = SimpleNamespace(supports=lambda *a: True, caldir=lambda: tmp_path, calibrate=_Calibrate(coverage))
    metadata = SimpleNamespace(usable_subbands=[0, 1, 2, 3],
                               antennas={"MC": SimpleNamespace(subbands=[0, 1, 2, 3]),
                                         "EF": SimpleNamespace(subbands=[0, 1, 2, 3])})
    obs = SimpleNamespace(_backend=backend, project_code="X", metadata=metadata, calibrator_field="C",
                          _state=SimpleNamespace(completed=lambda: completed))
    return CalibrateNamespace(obs)


def test_a_subband_the_scalar_bandpass_flagged_is_no_anomaly(tmp_path, monkeypatch):
    raised = []
    monkeypatch.setattr("vlbipy.namespaces.warnings.anomaly", raised.append)
    coverage = {"sbd2": {"MC": {1, 2, 3}, "EF": {0, 1, 2}}, "scalar_bp": {"MC": {1, 2, 3}, "EF": {0, 1, 2, 3}}}
    table = CalTable(cal_type="sbd2", path=str(tmp_path / "X.sbd2"))
    _namespace(tmp_path, ["scalar_bandpass"], coverage).verify_solutions(table, ["MC", "EF"])
    assert len(raised) == 1 and "EF" in raised[0] and "[3]" in raised[0]
    raised.clear()
    # The first pass: no scalar bandpass solved yet in this run, so a table on disk is an old one.
    _namespace(tmp_path, [], coverage).verify_solutions(table, ["MC", "EF"])
    assert len(raised) == 2
