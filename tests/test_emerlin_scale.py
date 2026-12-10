from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vlbipy.namespaces import CalibrateNamespace


@pytest.mark.parametrize("antennas", [[], ["AT", "PA", "MP"], ["Jb1"]])
@pytest.mark.parametrize("force", [False, True])
def test_no_outstations_returns_before_step_announcement(antennas, force):
    obs = SimpleNamespace(metadata=SimpleNamespace(antennas=antennas), _state=MagicMock())
    namespace = object.__new__(CalibrateNamespace)
    namespace._obs = obs

    assert namespace.emerlin_scale(force=force) is None
    obs._state.should_run.assert_not_called()
    obs._state.mark_complete.assert_not_called()


@pytest.mark.parametrize("config, expected", [({}, ["Cm", "Kn", "Jb1"]),
                                              ({"calibration": {"emerlin": {"hold_reference": True}}}, ["Cm", "Kn"])])
def test_jb_is_solved_with_the_outstations_by_default(config, expected):
    """Jb never triggers the e-MERLIN flux scale but is solved (and later held) with the outstations."""
    from vlbipy.namespaces import emerlin_antennas
    obs = SimpleNamespace(gaintables=[SimpleNamespace(cal_type="emgain")], config=config,
                          metadata=SimpleNamespace(antennas=["EF", "Cm", "Kn", "Jb1"]))
    assert emerlin_antennas(obs) == expected


def test_outstations_listed_without_data_do_not_trigger_the_flux_scale():
    """An antenna table lists every scheduled station: e-MERLIN outstations that recorded nothing are no e-MERLIN
    array, so the step does not even start (no flag snapshot, no coverage count)."""
    antenna = lambda name, observed: SimpleNamespace(name=name, observed=observed)  # noqa: E731
    listed = {"EF": antenna("EF", True), "JB": antenna("JB", True), "CM": antenna("CM", False),
              "KN": antenna("KN", False), "PI": antenna("PI", False)}
    metadata = SimpleNamespace(antennas=listed, observed_antennas=[a for a in listed.values() if a.observed])
    obs = SimpleNamespace(metadata=metadata, _state=MagicMock())
    namespace = object.__new__(CalibrateNamespace)
    namespace._obs = obs

    assert namespace.emerlin_scale() is None
    obs._state.should_run.assert_not_called()
