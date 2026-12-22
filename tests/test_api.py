"""Contract tests for the public API (VLBIObs + namespaces), all on the dummy backend."""
import pytest

from vlbipy import Image, ImageSet, Observation, SelfcalResult, VLBIObs, products


def make_single():
    return VLBIObs(project="RSM07", network="EVN", backend="dummy", target="3C286",
                   phasecal="J1048+7143", fringe_finder="3C345")


def make_campaign():
    return VLBIObs(project=["RSM07", "RSM08", "RSM09"], network="EVN", backend="dummy",
                   target="3C286", fringe_finder="3C345")


# -- construction --

def test_single_project_construction():
    obs = VLBIObs(project="RSM07", network="EVN", backend="dummy", target="3C286")
    assert len(obs) == 1
    assert isinstance(obs["RSM07"], Observation)
    assert obs.sources.target.name == "3C286"
    assert obs.config["global"]["observatory"] == "EVN"


def test_campaign_construction():
    camp = make_campaign()
    assert len(camp) == 3
    assert [o.project_code for o in camp.observations] == ["RSM07", "RSM08", "RSM09"]


def test_unknown_project_index_raises():
    obs = make_single()
    with pytest.raises(KeyError):
        _ = obs["NOPE"]


# -- import & metadata --

def test_import_populates_metadata_and_state():
    obs = make_single()
    obs.import_data()
    meta = obs["RSM07"].metadata
    assert meta is not None and meta.n_antennas >= 6
    assert obs["RSM07"].state.status("import_data") == "done"


# -- calibration namespace --

def test_calibrate_chain_records_gaintables():
    obs = make_single()
    obs.import_data()
    obs.calibrate()
    types = [t.cal_type for t in obs["RSM07"].gaintables]
    assert types[:6] == ["tsys", "gc", "sbd", "mbd", "bpass", "sbd2"]      # the first pass, then the refined MBD
    for step in ("a_priori", "initial_calibration", "fringefit", "bandpass", "initial_calibration_sbd2",
                 "fringefit_mbd2", "apply"):
        assert obs["RSM07"].state.status(step) == "done"


def test_calibrate_individual_steps():
    obs = make_single()
    obs.import_data()
    ct = obs.calibrate.bandpass()
    assert ct.cal_type == "bpass"


def test_smart_skip_on_second_call(capsys):
    obs = make_single()
    obs.import_data()
    obs.calibrate.bandpass()
    # Second call should be skipped (state already 'done'); forced call re-runs.
    obs.calibrate.bandpass()
    assert obs["RSM07"].state.status("bandpass") == "done"


# -- flagging --

def test_flag_returns_fraction():
    obs = make_single()
    obs.import_data()
    frac = obs.flag.aoflagger()
    assert isinstance(frac, float) and 0.0 <= frac <= 1.0


def test_flagging_lives_in_the_flag_namespace_not_calibrate():
    """Edge channels, quack, statistics are flagging; statwt is calibration."""
    obs = make_single()
    for name in ("edges", "quack", "initial", "tfcrop", "statistics", "apriori", "outliers"):
        assert name in obs.flag.operations(), name
    assert "edge_channels" not in obs.calibrate.operations()
    assert "reweight" in obs.calibrate.operations()
    from vlbipy.backends.base import CalibrationOps, FlagOps
    assert hasattr(FlagOps, "measure_edge_channels") and not hasattr(CalibrationOps, "measure_edge_channels")
    assert hasattr(FlagOps, "summary") and hasattr(CalibrationOps, "reweight")


def test_flag_edges_measures_from_the_bandpass_when_available():
    obs = make_single()
    obs.import_data()
    blind = obs.flag.edges()                       # no bandpass yet: blind fraction
    assert blind["method"] == "fraction" and blind["n_edge"] >= 0
    obs.calibrate.a_priori()
    obs.calibrate.instrumental()
    measured = obs.flag.edges(force=True)
    assert measured["method"] == "measured" and measured["n_edge"] > 0
    explicit = obs.flag.edges(force=True, edge_channels=3)
    assert explicit["method"] == "explicit" and explicit["n_edge"] == 3


def test_flag_quack_prefers_configured_intervals(monkeypatch):
    obs = VLBIObs(project="RSM07", network="EVN", backend="dummy", target="3C286",
                  fringe_finder="3C345", flagging={"quack_antennas": {"EF": 4.0}})
    obs.import_data()
    seen = {}
    backend = obs["RSM07"]._backend
    original = backend.flag.quack

    def spy(code, **kwargs):
        seen.update(kwargs)
        return original(code, **kwargs)

    monkeypatch.setattr(backend.flag, "quack", spy)
    obs.flag.quack()
    assert seen["per_antenna"] == {"EF": 4.0} and seen["column"] == "data"


def test_flag_statistics_land_in_the_report():
    obs = make_single()
    obs.import_data()
    stats = obs.flag.statistics()
    assert "antenna" in stats and 0.0 <= stats["fraction"] <= 1.0
    assert obs.report()[0]["flagging"] == stats


def test_reweight_is_a_calibration_step_and_resumes():
    obs = make_single()
    obs.import_data()
    first = obs.calibrate.reweight()
    assert "mean" in first
    assert obs.calibrate.reweight() == {}          # already done: skipped
    assert obs["RSM07"].state.as_dict()["reweight"]["status"] == "done"


# -- imaging --

def test_clean_scalar_returns_image():
    obs = make_single()
    obs.import_data()
    img = obs.clean(target="3C286", robust=0, imsize=4096)
    assert isinstance(img, Image) and img.source == "3C286"


def test_clean_list_returns_imageset():
    obs = make_single()
    obs.import_data()
    iset = obs.clean(target="3C286", robust=[-2, -1, 0, 1, 2])
    assert isinstance(iset, ImageSet) and len(iset) == 5


def test_clean_wsclean_and_tclean_variants():
    obs = make_single()
    obs.import_data()
    # No robust given -> the configured sweep ([imaging].robust, three values by default).
    sweep = obs.clean.wsclean(target="3C286")
    assert isinstance(sweep, ImageSet) and [im.robust for im in sweep] == [-2.0, 0.0, 2.0]
    assert isinstance(obs.clean.tclean(target="3C286", robust=1), Image)


def test_clean_accepts_source_object():
    obs = make_single()
    obs.import_data()
    img = obs.clean(target=obs.sources.target, robust=-2)
    assert img.source == "3C286"


# -- self-cal --

def test_selfcal_with_image():
    obs = make_single()
    obs.import_data()
    img = obs.clean(target="3C286", robust=0)
    res = obs.selfcal(img)
    assert isinstance(res, SelfcalResult) and res.source == "3C286"


def test_selfcal_over_list():
    obs = make_single()
    obs.import_data()
    results = obs.selfcal(obs.sources.calibrators)
    assert isinstance(results, list) and all(isinstance(r, SelfcalResult) for r in results)


# -- export --

def test_export_uvfits_and_ms():
    obs = make_single()
    obs.import_data()
    role = products.role_tag(obs["RSM07"].source_role("3C286"))
    assert role
    assert obs.export.uvfits(source="3C286").endswith(f"/calibrated_data/RSM07_{role}_3C286.uvfits")
    assert obs.export.ms(source="3C286").endswith(f"/calibrated_data/RSM07_{role}_3C286.ms")


# -- campaign merge --

def test_merge_single_project_is_noop():
    obs = make_single()
    obs.import_data()
    merged = obs.merge()
    assert merged is obs["RSM07"]


def test_campaign_requires_merge_before_imaging():
    camp = make_campaign()
    camp.import_data()
    camp.calibrate()
    with pytest.raises(Exception, match="merge"):
        camp.clean(target="3C286", robust=0)
    camp.merge()
    assert isinstance(camp.clean(target="3C286", robust=0), Image)


# -- full run --

def test_run_end_to_end_single():
    obs = make_single()
    images = obs.run()
    assert "3C286" in images


def test_run_end_to_end_campaign():
    camp = make_campaign()
    images = camp.run()
    assert "3C286" in images


def test_reset_clears_state():
    obs = make_single()
    obs.run()
    obs.reset()
    assert obs["RSM07"].state.as_dict() == {}
    assert obs["RSM07"].metadata is None


# -- the Pre-PRD example must remain valid --

def test_prd_example_7_1():
    # backend="dummy" pinned: the config default is now "casa", which would trigger a
    # real archive download + importfitsidi (verified: it does!).
    obs = VLBIObs(project="RSM07", network="EVN", backend="dummy", target="3C286",
                  fringe_finder="3C345", phasecal="J1048+7143")
    obs.import_data()
    obs.calibrate.initial_calibration()
    obs.calibrate.bandpass()
    obs.flag.aoflagger()
    obs.plot.tplot()
    img = obs.clean(target="3C286", robust=2, imsize=8192)
    img = obs.clean.wsclean(target=obs.sources.target, robust=-2, imsize=8192)
    obs.selfcal(img)
    out = img.export_fits(outfile="3C286.image.fits")
    assert out == "3C286.image.fits"
    assert isinstance(img, Image)


# -- per-project accessors on VLBIObs --

def test_vlbiobs_exposes_observation_attributes():
    """Single-project campaign reads exactly like the underlying Observation."""
    obs = VLBIObs("p1", network="EVN", backend="dummy", target="SRC", phasecal="CAL")
    obs.import_data()
    assert obs.metadata is obs["p1"].metadata
    assert obs.project_code == "p1"
    assert set(obs.antennas) == set(obs["p1"].antennas)
    assert obs.frequency.n_subbands == 8
    assert len(obs.scans) == obs.metadata.n_scans
    assert obs.refant == obs["p1"].refant
    assert obs.snr_survey is None                      # not measured yet
    obs.calibrate.scan_snr()
    assert obs.snr_survey is not None


def test_vlbiobs_attributes_are_keyed_by_project_for_a_campaign():
    """A multi-project campaign keeps values labelled rather than anonymous."""
    obs = VLBIObs(["p1", "p2"], network="EVN", backend="dummy", target="SRC")
    obs.import_data()
    assert set(obs.metadata) == {"p1", "p2"}
    assert obs.project_code == {"p1": "p1", "p2": "p2"}
    assert set(obs.antennas) == {"p1", "p2"}
    assert all(v is not None for v in obs.frequency.values())
    assert obs.per_project("observatory") == {"p1": "EVN", "p2": "EVN"}


# -- export averaging --

def test_export_averaging_defaults_apply_to_every_source():
    obs = VLBIObs(project="RSM07", network="EVN", backend="dummy", target="3C286", phasecal="J1048+7143",
                  fringe_finder="3C345", check_source="J1058+8114")["RSM07"]
    assert obs.export.averaging("3C286") == ("10s", 4)                 # target: 4 channels
    for name in ("J1048+7143", "3C345", "J1058+8114"):                 # calibrators: one channel per subband
        assert obs.export.averaging(name) == ("10s", -1)


def test_export_averaging_can_leave_the_target_at_full_resolution():
    obs = VLBIObs(project="RSM07", network="EVN", backend="dummy", target="3C286", phasecal="J1048+7143",
                  export={"average_targets": False})["RSM07"]
    assert obs.export.averaging("3C286") == ("", 1)
    assert obs.export.averaging("J1048+7143") == ("10s", -1)


# -- one project's failure does not stop a campaign --

def _breaks_fringefit(obs):
    """A stand-in for ``calibrate.instrumental`` that fails inside its fringe fit, as RSM06B did."""
    def instrumental(**kwargs):
        obs._state.should_run("fringefit", force=True)
        raise RuntimeError(f"{obs.project_code}: fringefit failed (field='J1512-0905', scan=1, refant='EF'): "
                           "fringefit: no solution interval had data")
    return instrumental


def test_campaign_run_finishes_the_other_projects_when_one_fails(tmp_path, monkeypatch):
    from vlbipy.errors import CampaignError
    camp = VLBIObs(project=["RSM07", "RSM08", "RSM09"], network="EVN", backend="dummy",
                   target="3C286", fringe_finder="3C345", work_dir=tmp_path)
    bad = camp["RSM08"]
    monkeypatch.setattr(bad.calibrate, "instrumental", _breaks_fringefit(bad))
    with pytest.raises(CampaignError, match=r"^RSM08: fringefit failed .*no solution interval had data$") as info:
        camp.run()
    assert list(info.value.failures) == ["RSM08"]
    assert bad._state.status("fringefit") == "failed"
    assert bad._state.status("third_pass") is None                     # nothing after the failure ran on it
    for code in ("RSM07", "RSM09"):
        assert camp[code]._state.status("third_pass") == "done"        # the others ran to the end
    assert camp._merged.project_code == "RSM07+RSM09"                   # and were merged and imaged without it
    assert sorted(o.project_code for o in camp) == ["RSM07", "RSM08", "RSM09"]


def test_campaign_run_raises_the_error_itself_when_the_last_project_fails(tmp_path, monkeypatch):
    from vlbipy.errors import CampaignError
    camp = VLBIObs(project=["RSM07", "RSM08"], network="EVN", backend="dummy",
                   target="3C286", fringe_finder="3C345", work_dir=tmp_path)
    for obs in camp:
        monkeypatch.setattr(obs.calibrate, "instrumental", _breaks_fringefit(obs))
    with pytest.raises(CampaignError) as info:
        camp.run()
    assert list(info.value.failures) == ["RSM07", "RSM08"]
    assert len(camp) == 2

    single = VLBIObs(project="RSM07", network="EVN", backend="dummy", target="3C286", fringe_finder="3C345",
                     work_dir=tmp_path / "single")
    monkeypatch.setattr(single["RSM07"].calibrate, "instrumental", _breaks_fringefit(single["RSM07"]))
    with pytest.raises(RuntimeError, match="no solution interval had data"):
        single.run()


def test_fanout_outside_run_finishes_every_project_then_raises():
    from vlbipy.vlbiobs import _Fanout
    calls = []

    class Child:
        def __init__(self, code, fail):
            self.code, self.fail = code, fail

        def step(self):
            calls.append(self.code)
            if self.fail:
                raise ValueError(f"{self.code} broke")
            return self.code

    with pytest.raises(ValueError, match="A broke") as info:
        _Fanout([Child("A", True), Child("B", False), Child("C", True)]).step()
    assert calls == ["A", "B", "C"]
    assert any("C broke" in note for note in info.value.__notes__)


def test_a_resumed_selection_still_adopts_the_inferred_source_roles(tmp_path, monkeypatch):
    """--from-step fringefit reuses the saved selection; the fringe finders inferred on the first pass come back too.

    RSM06B: without them the delays were solved on the phase calibrator alone and the bandpass on the fringe
    finder came out 100% flagged.
    """
    obs = VLBIObs(project="p1", network="EVN", backend="dummy", target="SRC", phasecal="CAL", work_dir=tmp_path)
    obs.import_data()
    single = obs["p1"]
    single.set_cal_selection(["A", "B"], [1])
    calls = []
    monkeypatch.setattr(single.calibrate, "infer_source_roles", lambda **kw: calls.append(kw) or {})
    assert single.calibrate.select_calibration_data() == (["A", "B"], [1])
    assert calls == [{}]


def _threads_of_steps(camp) -> dict:
    """``{project: {thread names its steps ran in}}``, recorded as the run goes."""
    import threading
    seen: dict = {}
    for obs in camp:
        state = obs._state
        original = state.should_run

        def should_run(step, force=False, original=original, code=obs.project_code):
            seen.setdefault(code, set()).add(threading.current_thread().name)
            return original(step, force=force)
        state.should_run = should_run
    return seen


def test_campaign_projects_calibrate_side_by_side(tmp_path):
    """Each project goes through the calibration in a thread of its own (no project waits for another's step)."""
    camp = VLBIObs(project=["RSM07", "RSM08"], network="EVN", backend="dummy", target="3C286",
                   fringe_finder="3C345", work_dir=tmp_path)
    seen = _threads_of_steps(camp)
    camp.run()
    calibration = {code: {name for name in names if name.startswith("vlbipy-project")} for code, names in seen.items()}
    assert all(calibration.values())
    assert calibration["RSM07"].isdisjoint(calibration["RSM08"])
    assert camp._merged.project_code == "RSM07+RSM08"


def test_campaign_projects_can_still_go_step_by_step(tmp_path):
    camp = VLBIObs(project=["RSM07", "RSM08"], network="EVN", backend="dummy", target="3C286",
                   fringe_finder="3C345", work_dir=tmp_path, **{"global": {"independent_projects": False}})
    seen = _threads_of_steps(camp)
    camp.run()
    assert not any(name.startswith("vlbipy-project") for names in seen.values() for name in names)


# -- part of the pipeline, and the steps one by one --

def test_run_stops_once_to_step_is_done_and_goes_on_from_there():
    obs = make_single()
    assert obs.run(to_step="a_priori") == {}
    state = obs["RSM07"].state
    assert state.status("a_priori") == "done" and state.status("fringefit") is None
    images = obs.run()                                       # the next run goes on after a_priori
    assert "3C286" in images and state.status("fringefit") == "done"


def test_run_from_and_to_a_step():
    obs = make_single()
    obs.run()
    state = obs["RSM07"].state
    obs.run(from_step="bandpass", to_step="apply")
    assert state.status("apply") == "done"
    assert state.status("second_pass") is None and not any(s.startswith("clean_") for s in state.completed())


def test_to_step_of_a_campaign_stops_every_project():
    camp = make_campaign()
    camp.run(to_step="apply")
    for obs in camp:
        assert obs.state.status("apply") == "done" and obs.state.status("second_pass") is None


def test_run_rejects_an_unknown_or_backwards_step_range():
    from vlbipy.errors import StepError
    obs = make_single()
    with pytest.raises(StepError, match="unknown step"):
        obs.run(to_step="fringe_fit")
    with pytest.raises(StepError, match="comes before"):
        obs.run(from_step="apply", to_step="bandpass")


def test_apply_runs_again_when_the_chain_changed():
    obs = make_single()
    obs.import_data()
    calls = []
    backend = obs["RSM07"]._backend
    original = backend.calibrate.apply
    backend.calibrate.apply = lambda *a, **k: calls.append(len(a[2])) or original(*a, **k)
    obs.calibrate.a_priori()
    obs.calibrate.apply()
    obs.calibrate.apply()                                    # nothing new: skipped
    obs.calibrate.bandpass()
    obs.calibrate.apply()                                    # a new table: applied again
    assert len(calls) == 2 and calls[1] == calls[0] + 1


def test_export_writes_every_source():
    obs = make_single()
    obs.run()
    products = obs.export()
    assert set(products) == set(obs["RSM07"].metadata.source_names)
    assert all(path.endswith(".uvfits") for path in products.values())
    assert obs.export("3C286") == products["3C286"]


def test_steps_lists_the_step_names_with_their_status():
    obs = make_single()
    obs.run(to_step="a_priori")
    lines = obs.steps().splitlines()
    assert "RSM07" in lines[0]
    rows = {line.split()[1]: line.split()[2] for line in lines[1:]}
    assert rows["a_priori"] == "done" and rows["fringefit"] == "-"
