"""Tests for Source / SourceSet role handling and phase-referencing."""
import pytest

from vlbipy.errors import SourceNotFoundError
from vlbipy.models import SourceType
from vlbipy.sources import SourceSet


def _cfg(**roles):
    return {k: v for k, v in roles.items()}


def test_roles_and_accessors():
    ss = SourceSet.from_config(_cfg(targets="3C286", phase_calibrators=["J1048+7143"],
                                    fringe_finders=["3C345"], check_sources=["JCHK"]))
    assert ss.target.name == "3C286"
    assert [s.name for s in ss.phase_calibrators] == ["J1048+7143"]
    assert [s.name for s in ss.fringe_finders] == ["3C345"]
    assert [s.name for s in ss.check_sources] == ["JCHK"]
    assert {s.name for s in ss.calibrators} == {"J1048+7143", "3C345"}
    assert ss["3C345"].source_type is SourceType.FRINGE_FINDER
    assert "3C286" in ss and len(ss) == 4


def test_ambiguous_target_raises():
    ss = SourceSet.from_config(_cfg(targets=["A", "B"]))
    with pytest.raises(SourceNotFoundError):
        _ = ss.target
    assert [s.name for s in ss.targets] == ["A", "B"]


def test_missing_target_raises():
    ss = SourceSet.from_config(_cfg(fringe_finders=["3C345"]))
    with pytest.raises(SourceNotFoundError):
        _ = ss.target


def test_unknown_name_raises():
    ss = SourceSet.from_config(_cfg(targets="3C286"))
    with pytest.raises(SourceNotFoundError):
        _ = ss["nope"]


def test_phase_referencing_explicit_mapping():
    ss = SourceSet.from_config(
        _cfg(targets=["T1"], phase_calibrators=["C1", "C2"], fringe_finders=["FF"]),
        phaseref_cfg={"T1": ["C2", "C1"]})
    cals = ss.calibrators_for("T1")
    assert [c.name for c in cals] == ["C2", "C1"]


def test_phase_referencing_fallback_order():
    # No mapping, but fringe finder present -> fall back to fringe finders.
    ss = SourceSet.from_config(_cfg(targets=["T1"], phase_calibrators=["C1"], fringe_finders=["FF"]))
    assert [c.name for c in ss.calibrators_for("T1")] == ["FF"]
    # No fringe finder -> fall back to phase calibrators.
    ss2 = SourceSet.from_config(_cfg(targets=["T1"], phase_calibrators=["C1"]))
    assert [c.name for c in ss2.calibrators_for("T1")] == ["C1"]
    # Nothing -> fall back to the target itself.
    ss3 = SourceSet.from_config(_cfg(targets=["T1"]))
    assert [c.name for c in ss3.calibrators_for("T1")] == ["T1"]


# -- role inference from the data ---------------------------------------------------------------

def _phaseref_metadata(cycle_scans=30, finder_scans=2, cal_duration=60.0, target_duration=180.0):
    """Metadata of a classic phase-referenced run: a fringe-finder snapshot then cal/target cycles."""
    from vlbipy.models import ObsMetadata, Scan

    scans, time, number = [], 0.0, 1
    for _ in range(finder_scans):
        scans.append(Scan(scan_number=number, source="FF", time_start=time, time_end=time + 300.0,
                          antennas=["EF", "WB", "JB"]))
        time, number = time + 400.0, number + 1
    for _ in range(cycle_scans):
        for source, duration in (("CAL", cal_duration), ("TGT", target_duration)):
            scans.append(Scan(scan_number=number, source=source, time_start=time,
                              time_end=time + duration, antennas=["EF", "WB", "JB"]))
            time, number = time + duration + 20.0, number + 1
    return ObsMetadata(project_code="p", scans=scans, source_names=["FF", "CAL", "TGT"],
                       source_coords={"FF": (180.0, 40.0), "CAL": (200.0, 41.0), "TGT": (200.5, 41.2)})


def _survey_for(metadata, levels: dict[str, float]):
    """One-polarization survey giving every antenna of every scan its source's SNR level."""
    from vlbipy.models import ScanSNRSurvey

    antennas = ["EF", "WB", "JB"]
    rows = [[float("nan")] + [levels.get(s.source, 0.0)] * (len(antennas) - 1) for s in metadata.scans]
    return ScanSNRSurvey(project_code="p", scan_numbers=[s.scan_number for s in metadata.scans],
                         scan_sources=[s.source for s in metadata.scans], antennas=antennas,
                         snr={"RR": rows}, refant="EF")


def test_inference_finds_the_fringe_finder_phase_calibrator_and_target():
    from vlbipy.sources import infer_source_roles

    metadata = _phaseref_metadata()
    survey = _survey_for(metadata, {"FF": 900.0, "CAL": 50.0, "TGT": 30.0})
    roles, phaseref = infer_source_roles(metadata, survey)
    assert roles == {"FF": SourceType.FRINGE_FINDER, "CAL": SourceType.PHASE_CALIBRATOR,
                     "TGT": SourceType.TARGET}
    assert phaseref == {"TGT": ["CAL"]}


def test_a_target_brighter_than_its_calibrator_is_still_the_target():
    # Brightness cannot decide a pair: the scan pattern (who opens the cycle, who is visited
    # more often, whose scans are shorter) does.
    from vlbipy.sources import infer_source_roles

    metadata = _phaseref_metadata()
    roles, _ = infer_source_roles(metadata, _survey_for(metadata, {"FF": 900.0, "CAL": 20.0, "TGT": 400.0}))
    assert roles["CAL"] is SourceType.PHASE_CALIBRATOR and roles["TGT"] is SourceType.TARGET


def test_a_declared_target_settles_which_member_of_the_pair_is_the_calibrator():
    from vlbipy.sources import infer_source_roles

    metadata = _phaseref_metadata(cal_duration=180.0, target_duration=60.0)   # pattern now misleads
    declared = {"CAL": SourceType.TARGET}
    roles, phaseref = infer_source_roles(metadata, _survey_for(metadata, {"FF": 900.0}), declared=declared)
    assert "CAL" not in roles                                   # declared roles are never returned
    assert roles["TGT"] is SourceType.PHASE_CALIBRATOR
    assert phaseref == {"CAL": ["TGT"]}


def test_sources_far_apart_are_not_treated_as_a_phase_reference_pair():
    from vlbipy.sources import infer_source_roles

    metadata = _phaseref_metadata()
    metadata.source_coords["TGT"] = (20.0, -40.0)               # ~100 deg from CAL
    roles, phaseref = infer_source_roles(metadata, _survey_for(metadata, {"FF": 900.0, "CAL": 50.0}))
    assert roles["CAL"] is SourceType.TARGET and roles["TGT"] is SourceType.TARGET
    assert phaseref == {}


def test_inference_works_without_a_survey():
    from vlbipy.sources import infer_source_roles

    roles, phaseref = infer_source_roles(_phaseref_metadata(), None)
    assert roles == {"FF": SourceType.FRINGE_FINDER, "CAL": SourceType.PHASE_CALIBRATOR,
                     "TGT": SourceType.TARGET}
    assert phaseref == {"TGT": ["CAL"]}


def test_an_undetected_snapshot_source_is_not_made_a_fringe_finder():
    from vlbipy.sources import infer_source_roles

    metadata = _phaseref_metadata()
    roles, _ = infer_source_roles(metadata, _survey_for(metadata, {"CAL": 50.0, "TGT": 30.0}))
    assert roles["FF"] is SourceType.OTHER


def test_a_snapshot_run_makes_its_best_source_the_fringe_finder_and_the_rest_targets():
    from vlbipy.models import ObsMetadata, Scan
    from vlbipy.sources import infer_source_roles

    scans = [Scan(scan_number=i + 1, source=name, time_start=i * 400.0, time_end=i * 400.0 + 300.0,
                  antennas=["EF", "WB", "JB"]) for i, name in enumerate(["A", "B", "C"])]
    metadata = ObsMetadata(project_code="p", scans=scans, source_names=["A", "B", "C"])
    roles, phaseref = infer_source_roles(metadata, _survey_for(metadata, {"A": 10.0, "B": 900.0, "C": 20.0}))
    assert roles == {"B": SourceType.FRINGE_FINDER, "A": SourceType.TARGET, "C": SourceType.TARGET}
    assert phaseref == {}


def test_a_single_source_observation_is_its_own_target():
    from vlbipy.models import ObsMetadata, Scan
    from vlbipy.sources import infer_source_roles

    scans = [Scan(scan_number=i + 1, source="ONLY", time_start=i * 400.0, time_end=i * 400.0 + 300.0,
                  antennas=["EF", "WB"]) for i in range(8)]
    metadata = ObsMetadata(project_code="p", scans=scans, source_names=["ONLY"])
    roles, _ = infer_source_roles(metadata, None)
    assert roles == {"ONLY": SourceType.TARGET}


def test_adding_an_inferred_source_never_overrides_a_declared_one():
    ss = SourceSet.from_config(_cfg(targets="TGT"))
    from vlbipy.sources import Source

    assert ss.add(Source(name="CAL", source_type=SourceType.PHASE_CALIBRATOR)) is True
    assert ss.add(Source(name="TGT", source_type=SourceType.PHASE_CALIBRATOR)) is False
    assert ss["TGT"].source_type is SourceType.TARGET
    assert [s.name for s in ss.phase_calibrators] == ["CAL"]


def test_pipeline_infers_roles_for_undeclared_sources_and_fills_the_calibrator_field():
    from vlbipy import VLBIObs

    obs = VLBIObs(project="RSM07", network="EVN", backend="dummy")
    obs.import_data()
    observation = obs["RSM07"]
    assert observation.sources.names == [] and observation.calibrator_field == ""
    roles = observation.calibrate.infer_source_roles()
    assert roles and observation.calibrator_field == ",".join(observation.metadata.source_names)
    assert observation.calibrate.infer_source_roles() == {}      # nothing left to infer


def test_declared_roles_stop_the_inference_from_running():
    from vlbipy import VLBIObs

    obs = VLBIObs(project="RSM07", network="EVN", backend="dummy", target="UNKNOWN")
    obs.import_data()
    observation = obs["RSM07"]
    assert observation.calibrate.infer_source_roles() == {}
    assert observation.sources["UNKNOWN"].source_type is SourceType.TARGET


def test_inferred_roles_are_persisted_and_reused_by_a_later_run(tmp_path, monkeypatch):
    """The inference costs a fringe fit per scan, so a resumed run must not repeat it."""
    from vlbipy import VLBIObs

    work = tmp_path / "proj"
    obs = VLBIObs(project="RSM07", network="EVN", backend="casa", work_dir=str(work))
    observation = obs["RSM07"]
    observation._metadata = _phaseref_metadata()
    observation._metadata.project_code = "RSM07"
    surveys = []

    def fake_scan_snr(*args, **kwargs):
        surveys.append(kwargs.get("field", ""))
        return _survey_for(observation._metadata, {"FF": 900.0, "CAL": 50.0, "TGT": 30.0})

    monkeypatch.setattr(observation.calibrate, "scan_snr", fake_scan_snr)
    roles = observation.calibrate.infer_source_roles()
    assert {n: r.value for n, r in roles.items()} == {"FF": "fringefinder", "CAL": "phasecal",
                                                      "TGT": "target"}
    assert len(surveys) == 1 and (work / ".source_roles.json").is_file()

    # A fresh Observation over the same work_dir reuses the stored answer: no second survey.
    again = VLBIObs(project="RSM07", network="EVN", backend="casa", work_dir=str(work))["RSM07"]
    again._metadata = observation._metadata
    monkeypatch.setattr(again.calibrate, "scan_snr", fake_scan_snr)
    reused = again.calibrate.infer_source_roles()
    assert {n: r.value for n, r in reused.items()} == {n: r.value for n, r in roles.items()}
    assert len(surveys) == 1
    assert again.sources.phase_referencing == {"TGT": ["CAL"]}


def test_a_declared_name_one_digit_off_an_observed_source_is_reported_as_a_typo(tmp_path):
    """``--phasecal J346-6024`` for J1346-6024: the run went on with the calibrator's role inferred, silently."""
    from vlbipy import VLBIObs
    from vlbipy.logging_utils import warnings
    from vlbipy.models import ObsMetadata

    warnings.reset()
    observation = VLBIObs(project="P1", network="LBA", backend="casa", work_dir=str(tmp_path), target="J1405-6118",
                          phasecal=["J346-6024", "J1355-6326"], fringe_finder="ABSENT")["P1"]
    observation._metadata = ObsMetadata(project_code="P1", source_names=["1057-797", "J1346-6024", "J1355-6326",
                                                                          "J1405-6118"])
    assert sorted(observation.restrict_sources_to_data()) == ["ABSENT", "J346-6024"]
    typos = [w for w in warnings.summary() if "typo" in w]
    assert len(typos) == 1 and "J346-6024" in typos[0] and "J1346-6024" in typos[0]   # ABSENT: just not observed
    warnings.reset()


def test_from_step_on_a_per_source_step_says_which_step_to_use(tmp_path):
    import pytest

    from vlbipy import VLBIObs
    from vlbipy.errors import StepError

    observation = VLBIObs(project="P1", network="LBA", backend="dummy", work_dir=str(tmp_path))["P1"]
    with pytest.raises(StepError, match="per-source step.*flag_smart_target"):
        observation.prepare_run(from_step="selfcal_J1346-6024")


def _multiview_metadata():
    """V589A-like: a fringe finder, two phase calibrators and a third source, all in the target's cycle
    (b T b a T a C T C ...)."""
    from vlbipy.models import ObsMetadata, Scan

    scans, time, number = [], 0.0, 1
    for _ in range(2):
        scans.append(Scan(scan_number=number, source="FF", time_start=time, time_end=time + 300.0,
                          antennas=["AT", "PA", "MP"]))
        time, number = time + 400.0, number + 1
    for _ in range(10):
        for pattern in (("CB", "TGT", "CB"), ("CA", "TGT", "CA"), ("CHK", "TGT", "CHK")):
            for source in pattern:
                duration = 220.0 if source == "TGT" else 100.0
                scans.append(Scan(scan_number=number, source=source, time_start=time, time_end=time + duration,
                                  antennas=["AT", "PA", "MP"]))
                time, number = time + duration + 20.0, number + 1
    return ObsMetadata(project_code="p", scans=scans, source_names=["FF", "CB", "CA", "TGT", "CHK"],
                       source_coords={"FF": (164.7, -80.1), "CB": (206.7, -60.4), "CA": (208.9, -63.4),
                                      "TGT": (211.3, -61.3), "CHK": (214.4, -59.8)})


def test_an_undeclared_source_in_the_cycle_of_declared_targets_is_a_check_source():
    """V589A: with the target and its phase calibrators declared, J1417-5950 became a second target."""
    from vlbipy.sources import infer_source_roles

    metadata = _multiview_metadata()
    declared = {"FF": SourceType.FRINGE_FINDER, "CB": SourceType.PHASE_CALIBRATOR,
                "CA": SourceType.PHASE_CALIBRATOR, "TGT": SourceType.TARGET}
    roles, phaseref = infer_source_roles(metadata, None, declared=declared)
    assert roles == {"CHK": SourceType.CHECK_SOURCE} and phaseref == {}
    # Only the target named: the pairing still finds a calibrator, and what is left over is a check source.
    roles, _ = infer_source_roles(metadata, None, declared={"TGT": SourceType.TARGET})
    assert roles["CHK"] in (SourceType.CHECK_SOURCE, SourceType.PHASE_CALIBRATOR)
    assert SourceType.TARGET not in roles.values()
    # Nothing declared: an unpaired revisited source is still a target, as before.
    roles, _ = infer_source_roles(metadata, None)
    assert SourceType.CHECK_SOURCE not in roles.values()


def test_roles_stored_by_an_earlier_inference_are_inferred_again(tmp_path):
    import json

    from vlbipy import VLBIObs
    from vlbipy.observation import SOURCE_ROLES_FILENAME, SOURCE_ROLES_VERSION

    work = tmp_path / "proj"
    work.mkdir()
    (work / SOURCE_ROLES_FILENAME).write_text(json.dumps({"roles": {"CHK": "target"}}))
    observation = VLBIObs(project="P1", network="LBA", backend="casa", work_dir=str(work))["P1"]
    assert observation.load_source_roles() == ({}, {})
    (work / SOURCE_ROLES_FILENAME).write_text(json.dumps({"version": SOURCE_ROLES_VERSION,
                                                          "roles": {"CHK": "checksource"}}))
    assert observation.load_source_roles() == ({"CHK": SourceType.CHECK_SOURCE}, {})


def test_a_resumed_run_infers_again_roles_stored_by_an_earlier_inference(tmp_path):
    """V589A resumed from the split: J1417-5950's stored "target" role is out of date, and no inference step
    runs; the structural inference gives it its role without a new survey."""
    import json

    from vlbipy import VLBIObs
    from vlbipy.observation import SOURCE_ROLES_FILENAME, SOURCE_ROLES_VERSION

    work = tmp_path / "proj"
    work.mkdir()
    (work / SOURCE_ROLES_FILENAME).write_text(json.dumps({"roles": {"CHK": "target"}}))
    config = {"sources": {"fringe_finders": ["FF"], "phase_calibrators": ["CB", "CA"], "targets": ["TGT"]}}
    observation = VLBIObs(project="P1", network="LBA", backend="casa", work_dir=str(work), config=config)["P1"]
    observation._metadata = _multiview_metadata()
    observation._metadata.project_code = "P1"
    adopted = observation.calibrate.reuse_source_roles()
    assert adopted == {"CHK": SourceType.CHECK_SOURCE}
    assert [s.name for s in observation.sources.check_sources] == ["CHK"]
    stored = json.loads((work / SOURCE_ROLES_FILENAME).read_text())
    assert stored["version"] == SOURCE_ROLES_VERSION and stored["roles"] == {"CHK": "checksource"}


# -- the e-MERLIN amplitude calibrator and sources seen by part of the array ----------------------------------------

def test_a_source_only_part_of_the_array_observed_is_judged_on_the_antennas_that_did():
    """One scan by two of six antennas, both detecting it: the array median (zero for the four that never pointed
    at it) said nobody did, and the source lost its fringe-finder role."""
    from vlbipy.models import ScanSNRSurvey
    from vlbipy.sources import infer_source_roles

    metadata = _phaseref_metadata()
    metadata.scans.append(type(metadata.scans[0])(scan_number=999, source="SUB", time_start=9e5, time_end=9e5 + 300,
                                                  antennas=["CM", "DA"]))
    metadata.source_names.append("SUB")
    antennas = ["EF", "WB", "JB", "MC", "CM", "DA"]
    rows = [[float("nan"), 50.0, 50.0, 50.0, 0.0, 0.0] if s.source != "SUB" else
            [float("nan"), 0.0, 0.0, 0.0, 40.0, 40.0] for s in metadata.scans]
    survey = ScanSNRSurvey(project_code="p", scan_numbers=[s.scan_number for s in metadata.scans],
                           scan_sources=[s.source for s in metadata.scans], antennas=antennas, snr={"RR": rows},
                           refant="EF")
    roles, _ = infer_source_roles(metadata, survey)
    assert roles["SUB"] is SourceType.FRINGE_FINDER
    rows = [row if s.source != "SUB" else [float("nan")] + [0.0] * 5 for row, s in zip(rows, metadata.scans)]
    survey.snr = {"RR": rows}
    assert infer_source_roles(metadata, survey)[0]["SUB"] is SourceType.OTHER


def _emerlin_observation(tmp_path, antennas, **roles):
    from vlbipy import VLBIObs
    from vlbipy.models import ObsMetadata, Scan

    observation = VLBIObs(project="P1", network="EVN", backend="casa", work_dir=str(tmp_path), **roles)["P1"]
    scans = [Scan(scan_number=1, source="3C286", time_start=0.0, time_end=480.0, antennas=list(antennas)),
             Scan(scan_number=2, source="J1905", time_start=600.0, time_end=900.0, antennas=["EF", "JB", "CM"])]
    observation._metadata = ObsMetadata(project_code="P1", scans=scans, source_names=["3C286", "J1905"],
                                        source_coords={"3C286": (202.8, 30.5), "J1905": (286.3, 19.7)})
    observation.restrict_sources_to_data()
    return observation


@pytest.mark.parametrize("roles", [{}, {"fringe_finder": "3C286"}, {"phasecal": ["3C286"], "target": "J1905"}])
def test_3c286_observed_by_emerlin_outstations_is_always_the_amplitude_calibrator(tmp_path, roles):
    observation = _emerlin_observation(tmp_path, ["JB", "CM", "DA", "KN", "PI"], **roles)
    assert [s.name for s in observation.sources.amplitude_calibrators] == ["3C286"]
    assert all("3C286" not in calibrators for calibrators in observation.sources.phase_referencing.values())
    # Adopted inferred roles never replace it.
    observation.adopt_source_roles({"3C286": SourceType.OTHER}, persist=False)
    assert observation.sources["3C286"].source_type is SourceType.AMPLITUDE_CALIBRATOR


def test_3c286_without_emerlin_outstations_keeps_its_role(tmp_path):
    observation = _emerlin_observation(tmp_path, ["EF", "JB", "WB"], fringe_finder="3C286")
    assert observation.sources.amplitude_calibrators == []
    assert observation.sources["3C286"].source_type is SourceType.FRINGE_FINDER


def test_the_raw_data_outlier_pass_cleans_every_calibrator_the_fringe_fit_solves_on(tmp_path):
    observation = _emerlin_observation(tmp_path, ["JB", "CM", "DA"], fringe_finder="J1905")
    assert observation.flag._smart_fields("precal") == ["J1905", "3C286"]
    assert observation.flag._smart_fields("target") == []


def test_the_amplitude_calibrator_noise_is_flagged_before_any_fringe_fit(tmp_path, monkeypatch):
    """The pre-calibration flagging flags the amplitude calibrator's noise stretches on the baselines among the
    outstations and Jb before its outlier pass, and only when its step runs."""
    observation = _emerlin_observation(tmp_path, ["JB", "CM", "DA", "KN", "PI"], fringe_finder="J1905")
    observation._metadata.antennas = ["EF", "JB", "CM", "DA", "KN", "PI"]
    calls = []
    monkeypatch.setattr(type(observation.calibrate), "_flag_without_signal",
                        lambda self, field, members, label="": calls.append((field, members)) or {})
    monkeypatch.setattr(type(observation.flag), "smart_enabled", lambda self: False)
    monkeypatch.setattr(type(observation.flag), "tfcrop", lambda self, **kwargs: calls.append("tfcrop") or 0.0)
    observation.flag.initial()
    assert calls == [("3C286", ["CM", "DA", "KN", "PI", "JB"]), "tfcrop"]
    observation._state.mark_complete("flag_tfcrop")
    calls.clear()
    observation.flag.initial()                                          # resumed: the step is done
    assert calls == ["tfcrop"]


def test_a_fringe_fit_resumed_after_the_precalibration_flagging_still_flags_the_noise_first(tmp_path, monkeypatch):
    """A run resumed after the pre-calibration flagging (or with its flags restored) never ran it: the fringe fit
    flags the amplitude calibrator's noise stretches itself before it solves."""
    import vlbipy.namespaces as namespaces
    observation = _emerlin_observation(tmp_path, ["JB", "CM", "DA", "KN", "PI"], fringe_finder="J1905")
    monkeypatch.setattr(namespaces, "_antennas_with_data", lambda metadata: ["EF", "JB", "CM", "DA", "KN", "PI"])
    calls = []

    class Stop(Exception):
        pass

    monkeypatch.setattr(type(observation.calibrate), "_flag_without_signal",
                        lambda self, field, members, label="": calls.append(("noise", field)) or {})

    def solve(code, field, refant, **kwargs):
        calls.append(("fringefit", field))
        raise Stop

    monkeypatch.setattr(observation._backend.calibrate, "fringefit", solve)
    with pytest.raises(Stop):
        observation.calibrate.fringefit(plot=False)
    assert calls == [("noise", "3C286"), ("fringefit", "J1905,3C286")]


def test_every_calibrator_is_fringe_fitted_the_amplitude_calibrator_included(tmp_path, monkeypatch):
    observation = _emerlin_observation(tmp_path, ["JB", "CM", "DA"], fringe_finder="J1905")
    asked = {}

    class Stop(Exception):
        pass

    def record(code, field, refant, **kwargs):
        asked["field"] = field
        raise Stop

    monkeypatch.setattr(observation._backend.calibrate, "fringefit", record)
    with pytest.raises(Stop):
        observation.calibrate.fringefit(plot=False)
    assert asked["field"].split(",") == ["J1905", "3C286"]
