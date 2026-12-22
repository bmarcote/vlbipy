"""``[selfcal].model = "closure"``: the calibrators self-calibrated against a model fitted without the station gains."""

import numpy as np
import pytest

from vlbipy.backends import difmap
from vlbipy.config import load_config
from vlbipy.errors import BackendError


class Obs:
    source = "3C454.3"

    def __init__(self, error=None):
        self.model, self.error = [{"type": "gauss", "flux": 1.0, "freepar": 7}], error

    model_flux = property(lambda self: sum(c["flux"] for c in self.model))

    def closurefit(self, ncomp, **kwargs):
        self.model = []                                   # as difmapy: the old model goes first
        if self.error:
            raise self.error
        self.asked = ncomp
        self.model = [{"type": "gauss", "flux": 2.0, "freepar": 7}, {"type": "gauss", "flux": 1.0, "freepar": 7}]
        return {"rchisq": 1.1, "corrections": {"EF": [1.0, 1.1]}}

    def _replace_model(self, components):
        self.model = list(components)


def test_the_closure_model_is_held_while_the_gains_are_solved():
    obs = Obs()
    assert difmap.closure_model(obs, 5)["rchisq"] == 1.1
    assert obs.asked == 5 and [c["freepar"] for c in obs.model] == [0, 0]


def test_without_closures_the_model_stays_as_it_was():
    obs = Obs(ValueError("no closures"))
    assert difmap.closure_model(obs, 5) is None
    assert obs.model == [{"type": "gauss", "flux": 1.0, "freepar": 7}]


def test_a_model_that_misses_the_closures_is_not_used():
    obs = Obs()
    good = obs.closurefit
    obs.closurefit = lambda ncomp, **k: {**good(ncomp), "rchisq": 19.8}
    assert difmap.closure_model(obs, 3) is None
    assert obs.model == [{"type": "gauss", "flux": 1.0, "freepar": 7}]


def test_an_old_difmapy_is_named():
    with pytest.raises(BackendError, match="update difmapy"):
        difmap.closure_model(object(), 5)


@pytest.mark.parametrize("self_model, refits", [("modelfit", True), ("closure", False)])
def test_calibrate_source_refits_the_model_between_the_gains_only_without_the_closure_model(monkeypatch, tmp_path,
                                                                                         self_model, refits):
    obs, events = Obs(), []
    obs.antennas = ["EF", "WB"]
    obs.copy = lambda: obs
    obs.gain_snapshot = lambda: {}
    obs.modelfit = lambda **k: events.append("modelfit") or {}
    obs.savecaltable = lambda path, **k: {"path": path}
    obs.auto_mapsize = lambda **k: None
    obs.station_gains = lambda: {}
    obs.wmodel = lambda path: events.append("wmodel")
    def phase(o, ladder, refit=True, **k):
        events.append(("phase", refit)); return o, []
    monkeypatch.setattr(difmap, "load", lambda *a, **k: obs)
    monkeypatch.setattr(difmap, "locate_source", lambda *a, **k: ({}, (0.0, 0.0)))
    monkeypatch.setattr(difmap, "fit_starting_model", lambda o: {"components": [], "rchisq": 1.0})
    monkeypatch.setattr(difmap, "fit_image_model", lambda o, **k: (o, {"rchisq": 1.0}))
    monkeypatch.setattr(difmap, "phase_selfcal", phase)
    monkeypatch.setattr(difmap, "_checked_modelfit", lambda result: result)
    monkeypatch.setattr(difmap, "amplitude_calibration", lambda o, *a, models, **k: events.append(("amplitude", tuple(models), [c["freepar"] for c in o.model])) or {})
    monkeypatch.setattr(difmap, "write_gain_record", lambda *a, **k: {"gain_per_if": {}})
    monkeypatch.setattr(difmap, "time_amplitude_selfcal", lambda o, *a, **k: (o, {"accepted": False, "table": ""}))
    monkeypatch.setattr(difmap, "model_misfit", lambda o: None)
    monkeypatch.setattr(difmap, "image_all_robust", lambda *a, **k: {})
    monkeypatch.setattr(difmap, "measure_structure", lambda *a, **k: {})
    difmap.calibrate_source("s.ms", "p.ms", str(tmp_path / "x"), solints=["scan"], model_components=5,
                            self_model=self_model)
    after = events[[i for i, e in enumerate(events) if e[0] == "amplitude"][0]:]
    assert (("phase", True) in after) is refits
    if not refits:
        assert after[0][1:] == (("current",), [0, 0])     # only this model, and held
        assert all(c["freepar"] == difmap.MODEL_FREE for c in obs.model)     # the images' fit may go on from it


def test_off_by_default():
    assert load_config(None)["selfcal"]["model"] == "modelfit"


@pytest.mark.parametrize("plain, given, kept", [(10.0, 4.0, "closure"), (4.0, 10.0, "plain")])
def test_the_images_start_from_the_better_of_both_model_fits(monkeypatch, tmp_path, plain, given, kept):
    class Image(Obs):
        name = "plain"

        def copy(self):
            other = Image()
            other.name = "closure"
            return other

        def clrmod(self):
            self.model = []

        def rmodel(self, path):
            self.model = [{"type": "gauss", "flux": 3.0, "freepar": 0}]
    seen = []

    def fit(o, **options):
        seen.append((o.name, [c["freepar"] for c in o.model], options))
        return o, {"rchisq": given if o.name == "closure" else plain}
    monkeypatch.setattr(difmap, "fit_starting_model", lambda o: None)
    monkeypatch.setattr(difmap, "fit_image_model", fit)
    assert difmap._better_start(Image(), str(tmp_path / "x.mod"), {"max_components": 5}).name == kept
    assert seen[1] == ("closure", [difmap.MODEL_FREE], {"max_components": 5})


def test_a_closure_model_that_cannot_be_fitted_is_no_loss(monkeypatch):
    class Broken(Obs):
        def copy(self):
            return Broken()

        def clrmod(self):
            self.model = []

        def rmodel(self, path):
            raise OSError("no such model")
    obs = Broken()
    monkeypatch.setattr(difmap, "fit_starting_model", lambda o: None)
    monkeypatch.setattr(difmap, "fit_image_model", lambda o, **k: (o, {"rchisq": 2.0}))
    assert difmap._better_start(obs, "gone.mod", {}) is obs
