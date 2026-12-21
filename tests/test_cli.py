"""Tests for CLI argument parsing (positional step/kind selectors)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vlbipy.cli import _cmd_plot, _relocate_selectors, build_parser, main


def parse(argv: list[str]):
    return _relocate_selectors(build_parser().parse_args(argv))


def test_calibrate_steps_positional_before_flags():
    args = parse(["calibrate", "bandpass", "fringefit", "-p", "RSM07"])
    assert args.steps == ["bandpass", "fringefit"]
    assert args.project == ["RSM07"]


def test_calibrate_steps_after_project_are_relocated():
    # -p is greedy (nargs='+'): trailing valid step names are moved back to steps.
    args = parse(["calibrate", "-p", "RSM07", "bandpass", "fringefit"])
    assert args.steps == ["bandpass", "fringefit"]
    assert args.project == ["RSM07"]


def test_calibrate_no_steps_runs_full_chain():
    args = parse(["calibrate", "-p", "RSM07"])
    assert args.steps == []


def test_calibrate_invalid_step_rejected():
    with pytest.raises(SystemExit):
        parse(["calibrate", "bandpss", "-p", "RSM07"])


def test_flag_steps_positional():
    args = parse(["flag", "autocorr", "edges", "-p", "RSM07"])
    assert args.steps == ["autocorr", "edges"]


def test_plot_kinds_positional_and_relocated():
    assert parse(["plot", "caltables", "-p", "RSM07"]).kinds == ["caltables"]
    assert parse(["plot", "-p", "RSM07", "caltables", "uv_coverage"]).kinds == ["caltables", "uv_coverage"]


def test_multi_project_codes_survive_relocation():
    args = parse(["calibrate", "-p", "RSM07", "RSM08", "bandpass"])
    assert args.project == ["RSM07", "RSM08"]
    assert args.steps == ["bandpass"]


def test_steps_after_target_are_relocated():
    args = parse(["calibrate", "-p", "RSM07", "-t", "3C286", "bandpass"])
    assert args.target == ["3C286"]
    assert args.steps == ["bandpass"]


def test_callib_flag_is_store_true_default_none():
    """--callib parses as True; absent it is None so defaults take effect."""
    assert parse(["calibrate", "-p", "RSM07"]).callib is None
    assert parse(["calibrate", "-p", "RSM07", "--callib"]).callib is True


def test_applycal_parser_accepts_parallel_gainfields():
    args = parse(["applycal", "data.ms", "one.G", "two.K", "--gainfield", "A", "B"])
    assert args.paths == ["data.ms", "one.G", "two.K"]
    assert args.gainfield == ["A", "B"]


def _casa_table(path, kind):
    """A directory that looks like a CASA table of ``kind`` (its table.info)."""
    path.mkdir()
    (path / "table.info").write_text(f"Type = {kind}\nSubType = \n")
    return path


def test_applycal_runs_natively_with_broadcast_values_in_any_order(tmp_path, monkeypatch):
    ms = _casa_table(tmp_path / "data.ms", "Measurement Set")
    first = _casa_table(tmp_path / "one.G", "Calibration")
    second = _casa_table(tmp_path / "two.K", "Calibration")
    native = MagicMock(return_value={})
    monkeypatch.setattr("vlbipy.solvers.applycal.applycal", native)
    # The tables first and the set last: recognised by their table type.
    assert main(["applycal", str(first), str(second), str(ms), "--gainfield", "A",
                 "--interp", "nearest", "--spwmap", "0,0", "--calwt", "false"]) == 0
    args, kwargs = native.call_args
    assert args[0] == str(ms.resolve()) and args[1] == [str(first.resolve()), str(second.resolve())]
    assert kwargs["gainfield"] == ["A", "A"] and kwargs["interp"] == ["nearest", "nearest"]
    assert kwargs["spwmap"] == ["0,0", "0,0"] and kwargs["calwt"] == ["false", "false"]
    assert kwargs["parang"] is False and kwargs["on_corrected"] is None     # the defaults: off, and by the set
    main(["applycal", str(ms), str(first), "--from-data", "--parang"])
    assert native.call_args.kwargs["on_corrected"] is False and native.call_args.kwargs["parang"] is True
    with pytest.raises(SystemExit):
        main(["applycal", str(ms), str(first), "--no-parang"])                 # on only with --parang


def test_applycal_casa_selections_build_tables_for_casa(tmp_path, monkeypatch):
    ms = tmp_path / "data.ms"
    first = tmp_path / "one.G"
    second = tmp_path / "two.K"
    ms.mkdir()
    first.mkdir()
    second.mkdir()
    backend = SimpleNamespace(data=MagicMock(), calibrate=MagicMock())
    monkeypatch.setattr("vlbipy.cli.get_backend", MagicMock(return_value=backend))
    assert main(["applycal", str(ms), str(first), str(second), "--gainfield", "A", "--timerange", "10:00~11:00",
                 "--interp", "nearest", "--spwmap", "0,0", "--calwt", "false"]) == 0
    tables = backend.calibrate.apply.call_args.args[2]
    assert [table.gainfield for table in tables] == ["A", "A"]
    assert [table.interp for table in tables] == ["nearest", "nearest"]
    assert [table.spwmap for table in tables] == [[0, 0], [0, 0]]
    assert [table.calwt for table in tables] == [False, False]
    assert backend.calibrate.apply.call_args.kwargs["timerange"] == "10:00~11:00"


def test_applycal_rejects_parallel_length_mismatch(tmp_path):
    ms = tmp_path / "data.ms"
    tables = [tmp_path / name for name in ("one.G", "two.G")]
    ms.mkdir()
    for table in tables:
        table.mkdir()
    with pytest.raises(SystemExit):
        main(["applycal", str(ms), *(str(table) for table in tables), "--interp", "a", "b", "c"])


def test_applycal_rejects_callib_with_tables(tmp_path):
    ms = tmp_path / "data.ms"
    table = tmp_path / "one.G"
    callib = tmp_path / "apply.txt"
    ms.mkdir()
    table.mkdir()
    callib.write_text("")
    with pytest.raises(SystemExit):
        main(["applycal", str(ms), str(table), "--callib", str(callib)])


def test_applycal_rejects_missing_paths(tmp_path):
    with pytest.raises(SystemExit):
        main(["applycal", str(tmp_path / "missing.ms"), str(tmp_path / "missing.G")])


def test_plot_ms_dispatches_to_casa_plot_ops(tmp_path, monkeypatch):
    ms = tmp_path / "data.ms"
    ms.mkdir()
    backend = SimpleNamespace(data=MagicMock(), plot=MagicMock())
    backend.plot.spectrum.return_value = ["spectrum.png"]
    backend.plot.diagnostic.return_value = "uv.png"
    monkeypatch.setattr("vlbipy.cli.get_backend", MagicMock(return_value=backend))
    assert main(["plot", "--ms", str(ms), "spectrum", "uv_coverage", "--field", "target",
                 "--scans", "1,2", "3", "--refant", "EF"]) == 0
    backend.plot.spectrum.assert_called_once()
    assert backend.plot.spectrum.call_args.kwargs["scans"] == [1, 2, 3]
    backend.plot.diagnostic.assert_called_once()


def test_existing_project_plot_path_is_unchanged():
    obs = MagicMock()
    obs.plot.caltables.return_value = "plot.png"
    args = SimpleNamespace(ms=None, kinds=["caltables"])
    assert _cmd_plot(obs, args) == 0
    obs.import_data.assert_called_once_with(force=False)
    obs.plot.caltables.assert_called_once_with()


def test_check_source_option_is_parsed():
    args = parse(["pipeline", "-p", "RSM07", "-t", "3C286", "--check-source", "J1048+7143"])
    assert args.check_source == ["J1048+7143"]


def test_list_steps_without_project_prints_every_step(capsys):
    """`vlbipy pipeline --list-steps` needs no project and lists the steps in execution order."""
    from vlbipy.observation import STEP_ORDER
    assert main(["pipeline", "--list-steps"]) == 0
    assert main(["--list-steps"]) == 0                      # the default subcommand is the pipeline
    listed = [line.split()[1] for line in capsys.readouterr().out.splitlines() if line[:3].strip().isdigit()]
    assert listed == STEP_ORDER * 2


def test_list_steps_with_project_shows_recorded_status(tmp_path, capsys):
    """With -p the listing carries the status recorded for each step of that project."""
    assert main(["pipeline", "-p", "TS01", "--backend", "dummy", "--target", "SRC", "--list-steps",
                 "--config", _dummy_config(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Pipeline steps of TS01" in out and "import_data" in out and "--from-step" in out


def test_version_option_prints_the_pyproject_version(capsys):
    """`vlbipy --version` prints the version written in pyproject.toml (and nothing is hard-coded)."""
    import tomllib
    from pathlib import Path
    import vlbipy
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as handle:
        declared = tomllib.load(handle)["project"]["version"]
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"vlbipy {declared}"
    assert vlbipy.__version__ == declared


def test_version_is_read_from_pyproject_with_metadata_fallback(tmp_path):
    """The version follows pyproject.toml at once; without one the installed metadata answers."""
    from importlib import metadata
    from vlbipy._version import UNKNOWN_VERSION, pyproject_version, read_version
    ours = tmp_path / "pyproject.toml"
    ours.write_text('[project]\nname = "vlbipy"\nversion = "9.8.7"\n')
    assert pyproject_version(ours) == "9.8.7" and read_version(ours) == "9.8.7"
    try:
        installed = metadata.version("vlbipy")
    except metadata.PackageNotFoundError:
        installed = UNKNOWN_VERSION
    other = tmp_path / "other.toml"
    other.write_text('[project]\nname = "something-else"\nversion = "1.0"\n')
    broken = tmp_path / "broken.toml"
    broken.write_text("[project\nname = ")
    dynamic = tmp_path / "dynamic.toml"
    dynamic.write_text('[project]\nname = "vlbipy"\ndynamic = ["version"]\n')
    for path in (other, broken, dynamic, tmp_path / "missing.toml"):
        assert pyproject_version(path) == "" and read_version(path) == installed


def _dummy_config(tmp_path) -> str:
    """Write a config pointing the working directory at ``tmp_path``; returns its path."""
    path = tmp_path / "cfg.toml"
    path.write_text(f'[global]\nwork_dir = "{tmp_path}"\n')
    return str(path)


def test_backend_option_takes_daskms_without_advertising_it(capsys):
    """``--backend dask-ms`` is accepted on the command line although the help does not list it."""
    from vlbipy.cli import build_parser
    parser = build_parser()
    args = parser.parse_args(["pipeline", "--backend", "dask-ms", "-p", "V589A"])
    assert args.backend == "dask-ms"
    with pytest.raises(SystemExit):
        parser.parse_args(["pipeline", "-h"])
    help_text = capsys.readouterr().out
    assert "--backend" in help_text and "dask" not in help_text.split("--backend", 1)[1].split("\n  -", 1)[0]


def test_daskms_backend_is_its_own_backend():
    """The dask-ms backend is registered apart from the CASA one and replaces its calibration engine."""
    pytest.importorskip("casatools")
    from vlbipy.backends.casa import CasaBackend, CasaCalibrationOps
    from vlbipy.backends.dask_ms import DaskMsBackend, DaskMsCalibrationOps
    assert DaskMsBackend.kind == "dask-ms" and CasaBackend.kind == "casa"
    assert DaskMsBackend.calibration_ops is DaskMsCalibrationOps
    assert CasaBackend.calibration_ops is CasaCalibrationOps
    for hook in ("_run_fringefit_task", "_run_bandpass_task", "_run_gaincal_task", "apply"):
        assert getattr(DaskMsCalibrationOps, hook) is not getattr(CasaCalibrationOps, hook)


def test_archive_credentials_are_accepted_by_every_pipeline_subcommand():
    """The pipeline downloads when no data is on disk, so --username/--password are not import-only."""
    for command in ("pipeline", "import", "calibrate", "flag", "summary"):
        args = parse([command, "-p", "EG078B", "--username", "eg078b", "--password", "secret"])
        assert (args.username, args.password) == ("eg078b", "secret")


def test_credentials_reach_the_import_config_but_not_the_project_file(tmp_path):
    """The credentials are in [import] for the download; the password is blanked in .project.json."""
    import json

    from vlbipy.cli import _build_obs
    args = parse(["pipeline", "-p", "TS01", "--backend", "dummy", "-t", "SRC", "--username", "ts01",
                  "--password", "secret", "--config", _dummy_config(tmp_path)])
    obs = _build_obs(args)
    assert (obs.config["import"]["username"], obs.config["import"]["password"]) == ("ts01", "secret")
    obs._observations[0]._backend.requires_data_files = True      # the dummy backend writes no project file
    obs._save_project(["TS01"], tmp_path)
    saved = json.loads((tmp_path / ".project.json").read_text())["config"]["import"]
    assert (saved["username"], saved["password"]) == ("ts01", "")
    assert obs.config["import"]["password"] == "secret"            # the running process keeps it


def test_a_resume_without_source_flags_keeps_the_previous_roles(tmp_path):
    """--from-step without -t/--phasecal/... uses the roles the earlier run saved instead of none."""
    import json

    from vlbipy.cli import _build_obs
    sources = {"fringe_finders": ["FF"], "phase_calibrators": ["PC"], "targets": ["SRC"], "check_sources": []}
    (tmp_path / ".project.json").write_text(json.dumps({"projects": ["TS01"], "config": {"sources": sources}}))
    obs = _build_obs(parse(["pipeline", "-p", "TS01", "--backend", "dummy", "--config", _dummy_config(tmp_path)]))
    assert obs.config["sources"]["phase_calibrators"] == ["PC"]
    assert [s.name for s in obs._observations[0].sources.phase_calibrators] == ["PC"]
    declared = _build_obs(parse(["pipeline", "-p", "TS01", "--backend", "dummy", "-t", "OTHER",
                                 "--config", _dummy_config(tmp_path)]))
    assert declared.config["sources"]["targets"] == ["OTHER"]          # declared roles win
    assert not declared.config["sources"].get("phase_calibrators")


def test_obsdate_is_a_common_option():
    """--obsdate matters wherever a download can happen, so every pipeline subcommand takes it."""
    for command in ("pipeline", "import", "calibrate", "summary"):
        assert parse([command, "-p", "EG078B", "--obsdate", "231015"]).obsdate == "231015"


def test_import_options_are_common_options():
    """--files and --replace-tsys act wherever the data get imported, the pipeline included."""
    for command in ("pipeline", "import", "calibrate", "flag", "summary"):
        args = parse([command, "-p", "EG078B", "--replace-tsys", "--files", "a.idi", "b.idi"])
        assert args.replace_tsys and args.files == ["a.idi", "b.idi"]


def test_import_options_reach_the_import_config(tmp_path):
    """The CLI import options become [import] overrides; a single --files value stays a glob string."""
    from vlbipy.cli import _build_obs
    args = parse(["pipeline", "-p", "TS01", "--backend", "dummy", "-t", "SRC", "--replace-tsys",
                  "--files", "*.IDI*", "--config", _dummy_config(tmp_path)])
    imp = _build_obs(args).config["import"]
    assert imp["replace_tsys"] is True and imp["files"] == "*.IDI*"
    args = parse(["pipeline", "-p", "TS01", "--backend", "dummy", "-t", "SRC", "--config", _dummy_config(tmp_path)])
    assert not _build_obs(args).config["import"].get("replace_tsys")


def test_files_before_a_selector_do_not_swallow_it():
    """`calibrate --files X bandpass`: the step name is moved out of the greedy --files."""
    args = parse(["calibrate", "-p", "TS01", "--files", "a.idi", "bandpass"])
    assert args.files == ["a.idi"] and args.steps == ["bandpass"]


def test_python_warnings_go_to_the_run_log_not_the_terminal(tmp_path, capfd):
    """numpy's "Mean of empty slice" and a solver's stdlib warning are logged, not printed on the terminal."""
    import warnings

    import numpy as np

    import logging

    from vlbipy.logging_utils import _logger, capture_python_warnings, capturing_python_warnings
    log = tmp_path / "run.log"
    handlers = list(logging.getLogger().handlers)
    with warnings.catch_warnings():                     # restores Python's own showwarning afterwards
        warnings.simplefilter("always")
        sinks = capture_python_warnings([log])
        try:
            assert capturing_python_warnings()
            np.nanmean(np.full(3, np.nan))
            logging.getLogger("vlbipy.solvers.apply").warning("table kind %r applied as a gain", "X")
        finally:
            for sink in sinks:
                _logger.remove(sink)
            logging.getLogger().handlers = handlers
    err = capfd.readouterr().err
    assert "Mean of empty slice" not in err and "applied as a gain" not in err
    text = log.read_text()
    assert "RuntimeWarning: Mean of empty slice" in text
    assert "WARNING | vlbipy.solvers.apply: table kind 'X' applied as a gain" in text
    assert not capturing_python_warnings()


def test_a_keyed_warning_repeated_by_a_later_pass_is_summarised_once():
    from vlbipy.logging_utils import WarningCollector
    collector = WarningCollector()
    collector.warn("first")
    collector.warn("CAL: HH 7/30", key=("X", "fringe-few", "CAL"))
    collector.warn("other")
    collector.warn("CAL: HH 0/30", key=("X", "fringe-few", "CAL"))       # the next pass, updated numbers
    assert collector.summary() == ["first", "CAL: HH 0/30", "other"]
    collector.reset()
    collector.warn("again", key=("X", "fringe-few", "CAL"))
    assert collector.summary() == ["again"]


def test_native_output_goes_to_the_log_not_the_terminal(capfd):
    """CASA's logger writes on the file descriptors directly (concat's SEVERE/WARN lines)."""
    import os
    from loguru import logger
    from vlbipy.logging_utils import native_output_to_log
    seen = []
    sink = logger.add(lambda message: seen.append(str(message)), level="DEBUG", format="{message}")
    try:
        with native_output_to_log("concat"):
            os.write(2, b"2026-11-06 21:45:55\tSEVERE\tgetcell::TIME\tno such row\n")
            os.write(1, b"WARN concat not fully consistent\n")
    finally:
        logger.remove(sink)
    out, err = capfd.readouterr()
    assert "SEVERE" not in err and "WARN" not in out
    assert any("concat: 2026-11-06 21:45:55\tSEVERE\tgetcell::TIME\tno such row" in line for line in seen)
    assert any("concat: WARN concat not fully consistent" in line for line in seen)


def test_many_heavily_flagged_antennas_make_one_console_line(capsys):
    """EM178: 14 antennas >= 90% flagged were 14 console lines; the summary still lists each."""
    from types import SimpleNamespace
    from vlbipy.logging_utils import configure_logging, warnings
    from vlbipy.namespaces import FlagNamespace
    configure_logging("INFO")
    report = {"fraction": 0.94, "antenna": {"EF": {"fraction": 0.91, "observable": 10},
                                            "JB": {"fraction": 0.95, "observable": 10},
                                            "WB": {"fraction": 0.50, "observable": 10}}}
    obs = SimpleNamespace(project_code="X", work_dir=".",
                          _backend=SimpleNamespace(supports=lambda *a: True, requires_data_files=False,
                                                   flag=SimpleNamespace(summary=lambda code: report)))
    warnings.reset()
    FlagNamespace(obs).statistics()
    err = capsys.readouterr().err
    assert err.count("ANOMALY") == 1 and "2 antennas have 91%-95% of their recorded data flagged: JB, EF" in err
    assert warnings.summary() == ["ANOMALY: X: antenna JB has 95% of its recorded data flagged",
                                  "ANOMALY: X: antenna EF has 91% of its recorded data flagged"]
    warnings.reset()


def test_report_builds_the_dashboard_of_every_project_of_a_campaign(monkeypatch):
    from types import SimpleNamespace
    from vlbipy import cli
    built = []
    monkeypatch.setattr("vlbipy.dashboard.build_dashboard", lambda o: built.append(o.project_code) or o.project_code)
    observations = [SimpleNamespace(project_code=code, flag=SimpleNamespace(statistics=lambda: None))
                    for code in ("e1a", "e1b")]
    obs = SimpleNamespace(observations=observations, import_data=lambda force=False: None,
                          campaign_report=lambda: None)
    assert cli._cmd_report(obs, SimpleNamespace(open=False)) == 0
    assert built == ["e1a", "e1b"]


def test_short_help_hides_the_rarely_needed_options_and_help_all_shows_them(capsys):
    """`vlbipy COMMAND -h` shows what most runs need and names the rest; --help-all shows every option."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(["pipeline", "-h"])
    short = capsys.readouterr().out
    for option in ("--project", "--target", "--from-step", "--to-step", "--scratch", "--list-steps"):
        assert option in short
    assert "--help-all" in short and "--phaseref-strategy" in short.split("more options", 1)[1]
    assert "Phase-referencing strategy" not in short
    with pytest.raises(SystemExit):
        main(["pipeline", "--help-all"])
    assert "Phase-referencing strategy" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--help"])
    top = capsys.readouterr().out
    assert "Reduce the data" in top and "--phaseref-strategy" not in top


def test_every_documented_step_command_parses():
    assert parse(["calibrate", "instrumental", "second_pass", "-p", "RSM07"]).steps == ["instrumental",
                                                                                      "second_pass"]
    assert parse(["flag", "-p", "RSM07", "apriori", "outliers"]).steps == ["apriori", "outliers"]
    assert parse(["pipeline", "-p", "RSM07", "--from-step", "bandpass", "--to-step", "apply"]).to_step == "apply"
    assert parse(["selfcal", "-p", "RSM07"]).command == "selfcal"
    assert parse(["run", "-p", "RSM07"]).command == "run"


def test_a_step_runs_with_force_only_when_it_takes_it():
    from vlbipy.cli import _run_step
    calls = []

    class Namespace:
        def with_force(self, *, force=False):
            calls.append(("with_force", force))

        def without_force(self):
            calls.append(("without_force",))

        def smart_outliers(self, *, force=False):
            calls.append(("smart_outliers", force))
    for step in ("with_force", "without_force", "smart-outliers"):
        _run_step(Namespace(), step, True)
    assert calls == [("with_force", True), ("without_force",), ("smart_outliers", True)]


def test_image_sources_do_not_replace_the_saved_roles(tmp_path):
    """`vlbipy image -t NAME` names what to image; the roles stay those the previous run saved."""
    import json

    from vlbipy.cli import _build_obs
    sources = {"fringe_finders": ["FF"], "phase_calibrators": ["PC"], "targets": ["SRC"], "check_sources": []}
    (tmp_path / ".project.json").write_text(json.dumps({"projects": ["TS01"], "config": {"sources": sources}}))
    args = parse(["image", "-p", "TS01", "--backend", "dummy", "-t", "PC", "--config", _dummy_config(tmp_path)])
    obs = _build_obs(args)
    assert args.target == ["PC"] and obs.config["sources"]["targets"] == ["SRC"]
    assert obs.config["sources"]["phase_calibrators"] == ["PC"]


def test_a_later_command_keeps_the_backend_and_network_of_the_previous_run(tmp_path):
    """`vlbipy export -p CODE` after a `--backend dask-ms` run works on that run's data, not the default backend."""
    import json

    from vlbipy.cli import _build_obs
    saved = {"global": {"backend": "dummy", "observatory": "VLBA"}, "sources": {"targets": ["SRC"]}}
    (tmp_path / ".project.json").write_text(json.dumps({"projects": ["TS01"], "config": saved}))
    config = _dummy_config(tmp_path)
    obs = _build_obs(parse(["export", "-p", "TS01", "--config", config]))
    assert (obs.config["global"]["backend"], obs.config["global"]["observatory"]) == ("dummy", "VLBA")
    given = _build_obs(parse(["export", "-p", "TS01", "-n", "EVN", "--backend", "dummy", "--config", config]))
    assert given.config["global"]["observatory"] == "EVN"
