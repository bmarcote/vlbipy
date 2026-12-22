"""Which fields a calibrator's self-calibration tables go to, without real data."""
from types import SimpleNamespace

import numpy as np
import pytest

from vlbipy.backends import difmap
from vlbipy.namespaces import SelfcalNamespace
from vlbipy.phaseref import PhaseRefPlan

FIELDS = ["FF", "PC", "TGT", "CHK"]


def _obs(tmp_path, *, references=("PC",), receivers=("TGT", "CHK"), inverse=False):
    """An observation with one fringe finder FF, a phase calibrator PC, a target TGT and a check source CHK."""
    tables = []
    completed = []
    obs = SimpleNamespace(
        work_dir=tmp_path, project_code="test", observatory="EVN", gaintables=tables, config={},
        sources=SimpleNamespace(fringe_finders=[SimpleNamespace(name="FF")],
                                phase_calibrators=[SimpleNamespace(name="PC")],
                                targets=[SimpleNamespace(name="TGT")], names=FIELDS),
        metadata=SimpleNamespace(source_names=FIELDS),
        _state=SimpleNamespace(should_run=lambda *a, **kw: True,
                               mark_complete=lambda step, **kw: completed.append(step)),
        _backend=SimpleNamespace(ms_path=lambda code: "parent.ms", requires_data_files=True,
                                 supports=lambda *a: False),
        _selfcal_results={},
        clean=SimpleNamespace(split_ms=lambda source, **kw: f"{source}.ms"),
        claim_products=lambda directory, source: tmp_path / directory / f"test_{source}",
        flag=SimpleNamespace(smart_enabled=lambda: False, phaseref_gaps=lambda **kw: {}),
        drop_gaintables=lambda steps: None,
        add_gaintable=lambda table, step: tables.append(table) or table,
    )
    plan = PhaseRefPlan("single", references=list(references), receivers=list(receivers), inverse=inverse)
    obs.phaseref_plan = lambda **kw: plan
    return obs


@pytest.fixture
def difmapy(tmp_path, monkeypatch):
    """A difmapy session that writes the separate phase and amplitude tables and the accumulated one."""
    def calibrate_source(split, parent, prefix, **kwargs):
        for suffix in (".phase", ".amp.G", ".all"):
            (tmp_path / f"{prefix}{suffix}").mkdir(parents=True)
        return {"images": {}, "rounds": [{"accepted": True, "solint": "60s"}],
                "phase_table": f"{prefix}.phase", "amplitude": {"caltable": f"{prefix}.amp.G"},
                "accumulated_table": f"{prefix}.all", "time_amplitude": {"table": ""}}

    monkeypatch.setattr(difmap, "calibrate_source", calibrate_source)


def _chain(obs):
    return {table.cal_type: (table.path.rsplit(".", 1)[-1] if not table.path.endswith(".amp.G") else "amp.G",
                             table.apply_to) for table in obs.gaintables}


def test_fringe_finder_phases_stay_on_the_fringe_finder(tmp_path, difmapy):
    """Only its amplitudes go to every field; the accumulated phase+amplitude table is not transferred."""
    obs = _obs(tmp_path)
    SelfcalNamespace(obs).calibrator("FF")
    assert _chain(obs) == {"selfamp_FF": ("amp.G", ""), "selfphase_FF": ("phase", "FF")}


def test_phase_calibrator_transfers_phases_and_amplitudes(tmp_path, difmapy):
    """The phase calibrator's accumulated table goes to itself, the target and the check source."""
    obs = _obs(tmp_path)
    SelfcalNamespace(obs).calibrator("PC")
    assert _chain(obs) == {"selfcal_PC": ("all", "PC,TGT,CHK")}


def test_transfer_phases_false_keeps_a_phase_calibrator_local(tmp_path, difmapy):
    """The explicit opt-out splits the tables like a fringe finder's."""
    obs = _obs(tmp_path)
    SelfcalNamespace(obs).calibrator("PC", transfer_phases=False)
    assert _chain(obs) == {"selfamp_PC": ("amp.G", "PC,TGT,CHK"), "selfphase_PC": ("phase", "PC")}


def test_fringe_finder_transfer_phases_true_sends_the_accumulated_table_everywhere(tmp_path, difmapy):
    obs = _obs(tmp_path)
    SelfcalNamespace(obs).calibrator("FF", transfer_phases=True)
    assert _chain(obs) == {"selfcal_FF": ("all", "")}


@pytest.mark.parametrize("inverse, expected", [(False, ["FF", "PC"]), (True, ["FF", "TGT"])])
def test_run_all_self_calibrates_the_phase_reference_sources(tmp_path, monkeypatch, inverse, expected):
    """With inverse phase referencing the stage self-calibrates the target, not the phase calibrator."""
    obs = _obs(tmp_path, references=("TGT",) if inverse else ("PC",),
               receivers=("PC", "CHK") if inverse else ("TGT", "CHK"), inverse=inverse)
    obs.calibrate = SimpleNamespace(apply=lambda **kw: None)
    obs.export = SimpleNamespace(per_source=lambda **kw: {})
    monkeypatch.setattr(SelfcalNamespace, "_self_calibrate_targets", lambda *a: {})     # tests/test_target_selfcal.py
    sessions = []
    monkeypatch.setattr(SelfcalNamespace, "calibrator", lambda self, name, **kw: sessions.append(name) or name)
    SelfcalNamespace(obs).run_all()
    assert sessions == expected


def test_inverse_target_tables_go_to_the_phase_calibrator(tmp_path, difmapy):
    """The target's self-calibration is transferred to the phase calibrator and the check source."""
    obs = _obs(tmp_path, references=("TGT",), receivers=("PC", "CHK"), inverse=True)
    SelfcalNamespace(obs).calibrator("TGT")
    assert _chain(obs) == {"selfcal_TGT": ("all", "PC,TGT,CHK")}


def test_run_all_carries_on_past_a_calibrator_that_cannot_be_self_calibrated(tmp_path, monkeypatch):
    """A fringe finder without unflagged data must not cost the phase calibrator its session."""
    obs = _obs(tmp_path)
    obs.calibrate = SimpleNamespace(apply=lambda **kw: None)
    obs.export = SimpleNamespace(per_source=lambda **kw: {})
    monkeypatch.setattr(SelfcalNamespace, "_self_calibrate_targets", lambda *a: {})     # tests/test_target_selfcal.py
    failed = {}
    obs._state.mark_failed = lambda step, error: failed.update({step: error})

    def calibrator(self, name, **kw):
        if name == "FF":
            raise RuntimeError("no unflagged data to estimate a resolution from")
        return name

    monkeypatch.setattr(SelfcalNamespace, "calibrator", calibrator)
    assert SelfcalNamespace(obs).run_all() == {"PC": "PC"}
    assert failed == {"selfcal_FF": "no unflagged data to estimate a resolution from"}


def test_run_all_fails_when_no_calibrator_can_be_self_calibrated(tmp_path, monkeypatch):
    obs = _obs(tmp_path)
    obs.calibrate = SimpleNamespace(apply=lambda **kw: None)
    obs._state.mark_failed = lambda step, error: None

    def calibrator(self, name, **kw):
        raise RuntimeError(f"nothing on {name}")

    monkeypatch.setattr(SelfcalNamespace, "calibrator", calibrator)
    with pytest.raises(RuntimeError, match="nothing on FF"):
        SelfcalNamespace(obs).run_all()


def test_the_total_amplitude_correction_multiplies_every_table_that_reaches_the_target():
    """Scalar bandpass x the fringe finders' amplitudes x the phase calibrator's; its local time curve is left out."""
    from vlbipy import dashboard
    tables = [{"cal_type": "scalar_bp", "path": "x", "apply_to": ""},
              {"cal_type": "selfamp_FF", "apply_to": ""}, {"cal_type": "selfphase_FF", "apply_to": "FF"},
              {"cal_type": "selfampt_FF", "apply_to": "FF"},
              {"cal_type": "selfcal_PC", "apply_to": "PC,TGT,CHK"}, {"cal_type": "selfampt_PC", "apply_to": "PC"}]
    entries = [{"source": "FF", "antennas": ["AA", "BB"], "subbands": [0, 1],
                "gain_per_if": {"AA": [2.0, 2.0], "BB": [None, None]}},
               {"source": "PC", "antennas": ["AA", "BB"], "subbands": [0, 1],
                "gain_per_if": {"AA": [0.5, 0.25], "BB": [1.5, 1.5]}}]
    antennas = [{"name": "AA", "observed": True, "subbands": [0, 1]}, {"name": "BB", "observed": True, "subbands": [1]}]
    scalar = {"AA": {(0, 0): 1.0, (0, 1): 1.1, (1, 0): 1.0, (1, 1): 1.0}}
    entry = dashboard.gain_total_entry(tables, entries, ["TGT", "CHK"], antennas, [[1.6e9], [1.7e9]], ["R", "L"],
                                       scalar)
    assert entry["factors"] == ["scalar_bp", "selfamp_FF", "selfcal_PC"]
    assert entry["subband_labels"] == ["SB 0 R", "SB 0 L", "SB 1 R", "SB 1 L"]
    assert entry["gain_per_if"]["AA"] == pytest.approx([1.0, 1.1, 0.5, 0.5])
    assert entry["gain_per_if"]["BB"] == [None, None, 1.5, 1.5]          # BB did not record subband 0
    obs = SimpleNamespace(phaseref_plan=lambda: PhaseRefPlan("single", references=["PC"], receivers=["TGT", "CHK"]),
                          sources=SimpleNamespace(fringe_finders=[SimpleNamespace(name="FF")], targets=[]))
    totals = dashboard._gain_totals(obs, [dict(t, path="") for t in tables], entries, antennas, [[1.6e9], [1.7e9]],
                                    ["RR", "RL", "LR", "LL"])
    assert [t["fields"] for t in totals] == [["PC", "TGT", "CHK"]]        # one chain of amplitudes for all three
    html = dashboard._gain_section({"gain_total": totals, "gain_corrections": entries})
    assert html.index("Total") < html.index(">FF ") and 'class="active" data-panel="gains-total' in html


def test_selfcal_amplitudes_are_per_station_and_subband(tmp_path, monkeypatch):
    """[selfcal]: the Bayesian gscale corrects every subband, each around its station's level (bayes_if_sigma 0.1);
    bayes_if_sigma = 0 judges every subband on its own."""
    seen = []

    def calibrate_source(split, parent, prefix, **kwargs):
        seen.append(kwargs)
        (tmp_path / f"{prefix}.amp.G").mkdir(parents=True, exist_ok=True)
        return {"images": {}, "rounds": [], "phase_table": "", "amplitude": {"caltable": f"{prefix}.amp.G"},
                "accumulated_table": "", "time_amplitude": {"table": ""}}

    monkeypatch.setattr(difmap, "calibrate_source", calibrate_source)
    SelfcalNamespace(_obs(tmp_path)).calibrator("FF")
    assert seen[-1]["bayes_per_if"] is True and seen[-1]["bayes_if_sigma"] == pytest.approx(0.1)
    obs = _obs(tmp_path)
    obs.config = {"selfcal": {"bayes_if_sigma": 0}}
    SelfcalNamespace(obs).calibrator("FF")
    assert seen[-1]["bayes_if_sigma"] is None


def _with_check_source(obs):
    obs.sources.check_sources = [SimpleNamespace(name="CHK")]
    obs.calibrate = SimpleNamespace(apply=lambda **kw: None)
    obs._state.mark_failed = lambda *a, **kw: None
    return obs


@pytest.mark.parametrize("snr, used", [(45.0, True), (8.0, False)])
def test_a_bright_check_source_refines_the_targets_only(tmp_path, monkeypatch, snr, used):
    """Its self-calibrated phases go to the targets; its own images stay phase-referenced (not applied to it)."""
    calls = {}

    def refine(split, parent, prefix, **kwargs):
        calls.update(kwargs, split=split)
        table = tmp_path / f"{prefix}.check.phase"
        if snr >= kwargs["min_snr"]:
            table.mkdir(parents=True)
        return {"snr": snr, "used": snr >= kwargs["min_snr"], "table": str(table), "solint": kwargs["solint"]}

    monkeypatch.setattr(difmap, "refine_from_check_source", refine)
    obs = _with_check_source(_obs(tmp_path))
    reports = SelfcalNamespace(obs)._refine_from_check_sources(set(FIELDS))
    assert reports["CHK"]["snr"] == snr and calls["split"] == "CHK.ms"
    assert (calls["min_snr"], calls["solint"], calls["max_components"]) == (20.0, "30min", 5)
    assert _chain(obs) == ({"selfphase_CHK": ("phase", "TGT")} if used else {})


def test_check_refine_false_leaves_the_targets_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(difmap, "refine_from_check_source", lambda *a, **k: pytest.fail("must not run"))
    obs = _with_check_source(_obs(tmp_path))
    obs.config = {"selfcal": {"check_refine": False}}
    assert SelfcalNamespace(obs)._refine_from_check_sources(set(FIELDS)) == {} and obs.gaintables == []


@pytest.mark.parametrize("allowed, refined", [(["CHK2"], ["CHK2"]), ("CHK", ["CHK"]), ([], [])])
def test_check_refine_names_the_check_sources_that_refine(tmp_path, monkeypatch, allowed, refined):
    """A calibrator demoted to check source stays a pure check while another check source still refines."""
    seen = []

    def refine(split, parent, prefix, **kwargs):
        seen.append(split)
        table = tmp_path / f"{split}.check.phase"
        table.mkdir(parents=True)
        return {"snr": 45.0, "used": True, "table": str(table), "solint": kwargs["solint"]}

    monkeypatch.setattr(difmap, "refine_from_check_source", refine)
    obs = _with_check_source(_obs(tmp_path))
    obs.sources.check_sources.append(SimpleNamespace(name="CHK2"))
    obs.config = {"selfcal": {"check_refine": allowed}}
    reports = SelfcalNamespace(obs)._refine_from_check_sources(set(FIELDS) | {"CHK2"})
    assert sorted(reports) == refined and seen == [f"{name}.ms" for name in refined]
    assert _chain(obs) == {f"selfphase_{name}": ("phase", "TGT") for name in refined}


def test_the_amplitude_corrections_reach_every_field_and_the_band_part_the_receivers(tmp_path, monkeypatch):
    from vlbipy.solvers import ampcal
    seen = {}

    def solve(parent, refs, calibrators, ampt, out_dir, code, **kwargs):
        seen.update(refs=dict(refs), calibrators=dict(calibrators), ampt=list(ampt))
        for name in ("ampcal_subband", "ampcal_band"):
            (tmp_path / name).mkdir()
        return {"subband": str(tmp_path / "ampcal_subband"), "band": str(tmp_path / "ampcal_band"),
                "report": {"static_percent": {"AT": {}}, "subband_time_percent": {}, "band_percent": {"AT": 20.0}}}

    monkeypatch.setattr(ampcal, "solve", solve)
    obs = _obs(tmp_path, references=("PC",), receivers=("TGT", "CHK"))
    for name in FIELDS:
        (tmp_path / f"{name}.ms").mkdir()
    obs.clean = SimpleNamespace(split_ms=lambda source, **kw: str(tmp_path / f"{source}.ms"))
    (tmp_path / "selfcal").mkdir()
    obs._state.mark_failed = lambda *a, **kw: None
    assert SelfcalNamespace(obs)._amplitude_from_calibrators(set(FIELDS), ["FF"], ["PC"])
    assert set(seen["calibrators"]) == {"FF", "PC"} and set(seen["refs"]) == {"PC"}
    by_type = {t.cal_type: t.apply_to for t in obs.gaintables}
    assert by_type == {"ampcal_subband": "", "ampcal_band": "TGT,CHK"}
    assert obs._chain_changed_after_selfcal


def test_anchor_shift_measures_how_far_the_held_stations_move_the_others():
    """Jb held, every other station x0.57 in 14 subbands: a 43% move of the array's flux scale."""
    from vlbipy.backends.difmap import anchor_shift
    report = {"stations": [{"station": "JB", "has_data": True}, {"station": "EF", "has_data": True},
                           {"station": "MC", "has_data": True}, {"station": "MP", "has_data": False}],
              "corrections_per_if": {"JB": [1.0, 1.0], "EF": [0.56, 0.95], "MC": [0.58, 0.97], "MP": [1.0, 1.0]}}
    assert anchor_shift(report, ["JB"]) == pytest.approx(0.43)
    assert anchor_shift(report, ["JB", "EF", "MC"]) is None


@pytest.mark.parametrize("coords, expected", [
    # The near check source (0.12 deg, inside the 0.33 deg to the phase calibrator) refines; the far one does not.
    ({"PC": (287.927, 19.867), "TGT": (288.265, 19.773), "CHK": (288.205, 19.667), "CHK2": (291.35, 21.10)},
     {"CHK": ["TGT"]}),
    # Both further from the target than its phase calibrator: neither.
    ({"PC": (288.2, 19.78), "TGT": (288.265, 19.773), "CHK": (288.205, 19.667), "CHK2": (291.35, 21.10)}, {}),
])
def test_a_target_takes_its_nearest_check_source_only(tmp_path, coords, expected):
    obs = _with_check_source(_obs(tmp_path))
    obs.metadata = SimpleNamespace(source_names=FIELDS + ["CHK2"], source_coords=coords)
    assert SelfcalNamespace(obs)._check_assignment(["CHK", "CHK2"], ["TGT"]) == expected


def test_without_coordinates_one_check_source_refines():
    obs = SimpleNamespace(metadata=SimpleNamespace(source_names=FIELDS), config={})
    namespace = object.__new__(SelfcalNamespace)
    namespace._obs = obs
    assert namespace._check_assignment(["CHK", "CHK2"], ["TGT"]) == {"CHK": ["TGT"]}


def test_a_fringe_finder_amplitude_table_skips_the_finders_solved_before_it(tmp_path, difmapy):
    """The finders are self-calibrated in turn; each one's own session is its calibration, so a later finder's
    amplitudes go to every field but the earlier finders (the first one's still reach every field)."""
    obs = _obs(tmp_path)
    obs.sources.fringe_finders = [SimpleNamespace(name="FF"), SimpleNamespace(name="FF2")]
    obs.metadata.source_names = obs.sources.names = ["FF", "FF2", "PC", "TGT", "CHK"]
    SelfcalNamespace(obs).calibrator("FF")
    SelfcalNamespace(obs).calibrator("FF2")
    chain = _chain(obs)
    assert chain["selfamp_FF"] == ("amp.G", "") and chain["selfamp_FF2"] == ("amp.G", "FF2,PC,TGT,CHK")


@pytest.mark.parametrize("misfit, applied", [(0.02, ""), (0.08, ""), (0.12, "FF"), (None, "")])
def test_a_fringe_finder_whose_model_misses_its_data_keeps_its_amplitudes(tmp_path, monkeypatch, misfit, applied):
    """A model this far from the data (a source the long baselines resolve) gives station gains carrying its
    error: they calibrate the finder only. Without a measure the table transfers as before."""
    def calibrate_source(split, parent, prefix, **kwargs):
        for suffix in (".phase", ".amp.G"):
            (tmp_path / f"{prefix}{suffix}").mkdir(parents=True)
        return {"images": {}, "rounds": [{"accepted": True, "solint": "60s"}], "phase_table": f"{prefix}.phase",
                "amplitude": {"caltable": f"{prefix}.amp.G"}, "time_amplitude": {"table": ""},
                "model_misfit": misfit}

    monkeypatch.setattr(difmap, "calibrate_source", calibrate_source)
    obs = _obs(tmp_path)
    SelfcalNamespace(obs).calibrator("FF")
    assert _chain(obs)["selfamp_FF"] == ("amp.G", applied)


def test_the_model_misfit_is_the_unexplained_fraction_of_the_amplitude():
    """sqrt((chisq - ndata) / sum w|M|^2): noise alone reads 0, a model 10% off reads 0.1 whatever the flux."""
    rng = np.random.default_rng(3)

    class Core:
        def __init__(self, vis, model):
            self.vis, self.model = vis, model

        def stream_vis(self):
            return self.vis, np.ones(self.vis.shape)

        def stream_model(self):
            return self.model

        def selection(self):
            return {"if_used": [True]}

    noise = (rng.normal(size=(200000, 1)) + 1j * rng.normal(size=(200000, 1)))
    for flux in (0.05, 5.0):
        model = np.full((200000, 1), flux * 100, complex)              # unit weights: noise sigma 1 per part
        assert difmap.model_misfit(SimpleNamespace(_core=Core(model + noise, model))) < 0.01
        off = SimpleNamespace(_core=Core(model * 1.1 + noise, model))
        assert difmap.model_misfit(off) == pytest.approx(0.1, abs=0.005)
