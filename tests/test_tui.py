"""The terminal display of a run: the events the pipeline writes (vlbipy.live), what is read back from them and from
the working directory (vlbipy.runview), and the Textual application that draws it (vlbipy.tui)."""
import asyncio
import io
import json
import os
import time
from pathlib import Path

import pytest
from rich.console import Console

from vlbipy import live
from vlbipy.observation import STEP_ORDER
from vlbipy.runview import (DONE, EARLIER, FAILED, NOT_NEEDED, PENDING, RUNNING, RunView, band_of, section_of,
                            step_info)
from vlbipy.state import StepState


def events_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def followed(tmp_path):
    """A run of project TS01 in ``tmp_path/TS01`` being followed; ended afterwards."""
    work = tmp_path / "TS01"
    work.mkdir()
    live.start_run([("TS01", work)], ["run", "-p", "TS01"])
    yield work
    live.stop_run(None)


def test_nothing_is_written_unless_a_run_is_followed(tmp_path):
    """A notebook or a test using StepState leaves no events file behind."""
    live.stop_run(None)
    state = StepState("TS01", tmp_path)
    assert state.should_run("import_data")
    state.mark_complete("import_data")
    assert not (tmp_path / live.LIVE_FILENAME).exists() and not live.enabled()


def test_steps_progress_and_warnings_become_events(followed):
    """The start, end, skip and failure of a step, the progress bars of its jobs and its warnings, each an event
    tagged with the step that ran in that thread."""
    from vlbipy.logging_utils import get_logger
    from vlbipy.progress import track_jobs
    state = StepState("TS01", followed)
    assert state.should_run("import_data")
    with track_jobs("import 3 files", 3) as advance:
        for _ in range(3):
            advance()
    get_logger().warning("TS01: antenna XX has no data")
    state.mark_complete("import_data")
    assert not state.should_run("import_data")                      # done: skipped
    assert state.should_run("fringefit")
    state.mark_failed("fringefit", "no fringes on any calibrator")
    live.stop_run(1)
    events = events_of(followed / live.LIVE_FILENAME)
    kinds = [e["ev"] for e in events]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end" and events[-1]["exit_code"] == 1
    assert events[0]["work_dir"] == str(followed) and events[0]["pid"] == os.getpid()
    progress = [e for e in events if e["ev"] == "progress"]
    assert progress[0]["done"] == 0 and progress[-1]["done"] == 3 and progress[-1]["total"] == 3
    assert {e["step"] for e in progress} == {"import_data"} and "progress_end" in kinds
    warning = next(e for e in events if e["ev"] == "log" and e["level"] == "WARNING")
    assert warning["step"] == "import_data" and "XX has no data" in warning["message"]
    assert [(e["ev"], e["step"]) for e in events if e["ev"].startswith("step_")] == [
        ("step_start", "import_data"), ("step_done", "import_data"), ("step_skip", "import_data"),
        ("step_start", "fringefit"), ("step_failed", "fringefit")]


def test_the_extra_file_of_the_display_gets_every_project(tmp_path, monkeypatch):
    """``$VLBIPY_LIVE_FILE`` (set by ``vlbipy pipeline --tui``) receives the events of all the projects of a run."""
    extra = tmp_path / "events.jsonl"
    monkeypatch.setenv(live.LIVE_FILE_ENV, str(extra))
    live.start_run([("A1", tmp_path / "A1"), ("B1", tmp_path / "B1")])
    StepState("B1", tmp_path / "B1").should_run("split")
    live.stop_run(0)
    events = events_of(extra)
    assert {e["project"] for e in events if e["ev"] == "run_start"} == {"A1", "B1"}
    assert [e["project"] for e in events if e["ev"] == "step_start"] == ["B1"]
    assert not any(e["ev"] == "step_start" for e in events_of(tmp_path / "A1" / live.LIVE_FILENAME))


def test_informational_lines_are_sampled(followed, monkeypatch):
    """Of the many informational lines of a step, at most one a second is kept; every warning is."""
    from vlbipy.logging_utils import get_logger
    StepState("TS01", followed).should_run("apply")
    for i in range(50):
        get_logger().info("applying table {}", i)
    for i in range(3):
        get_logger().warning("warning {}", i)
    events = [e for e in events_of(followed / live.LIVE_FILENAME) if e["ev"] == "log"]
    assert sum(e["level"] == "INFO" for e in events) == 1
    assert sum(e["level"] == "WARNING" for e in events) == 3


# -- reading a run back --

def write_work_dir(work: Path, *, phase_centres: bool = False) -> None:
    """The files a pipeline leaves after the import, for a small EVN project."""
    work.mkdir(parents=True, exist_ok=True)
    metadata = {
        "project_code": "ts01", "obs_date": "2026-06-05", "time_range": [5287417200.0, 5287428000.0],
        "freq_setup": {"ref_freq": 4.99e9, "total_bandwidth": 256e6, "n_subbands": 8, "n_channels": 64,
                       "polarizations": ["RR", "RL", "LR", "LL"]},
        "antennas": {"EF": {"observed": True, "subbands": list(range(8)), "n_scans": 10},
                     "WB": {"observed": True, "subbands": [0, 1, 2, 3], "n_scans": 10},
                     "JB": {"observed": False, "subbands": [], "n_scans": 0},
                     "O8": {"observed": True, "subbands": list(range(8)), "n_scans": 10}},
        "scans": [{"source": "J0000+0000"}] * 3 + [{"source": "TARGET"}] * 2 + [{"source": "3C84"}],
        "source_names": ["3C84", "J0000+0000", "TARGET", "OTHER"]}
    (work / ".metadata.json").write_text(json.dumps(metadata))
    (work / ".project.json").write_text(json.dumps({"config": {"global": {"observatory": "EVN"}, "sources": {
        "targets": ["TARGET"], "phase_calibrators": ["J0000+0000"], "fringe_finders": ["3C84"]}}}))
    (work / ".flag_statistics.json").write_text(json.dumps(
        {"fraction": 0.25, "antenna": {"EF": {"fraction": 0.2}, "WB": {"fraction": 0.6}, "O8": {"fraction": 1.0}}}))
    if phase_centres:
        (work / ".phase_centres.json").write_text(json.dumps(
            {"TARGETB": {"ms": "ts01_target_TARGETB.mms", "reference": "TARGET", "separation_arcsec": 24.1}}))


def test_the_observation_is_described_from_the_files_of_the_working_directory(tmp_path):
    work = tmp_path / "ts01"
    view = RunView(work_dirs=[work])
    view.poll()
    assert view.projects["ts01"].info() == {"code": "TS01", "network": "", "sources": []}    # nothing yet
    write_work_dir(work)
    view.poll()
    info = view.projects["ts01"].info()
    assert (info["code"], info["network"], info["band"], info["date"]) == ("TS01", "EVN", "C", "2026-06-05")
    assert info["bitrate_mbps"] == 2048 and info["n_subbands"] == 8 and round(info["wavelength_cm"], 1) == 6.0
    assert info["time"] == "23:00–02:00 UTC" and info["hours"] == 3
    assert [(s["name"], s["role"], s["scans"]) for s in info["sources"]] == [
        ("3C84", "fringe finder", 1), ("J0000+0000", "phase calibrator", 3), ("TARGET", "target", 2),
        ("OTHER", "", None)]
    assert {a["name"]: (a["status"], len(a["subbands"])) for a in info["antennas"]} == {
        "EF": ("ok", 8), "WB": ("ok", 4), "JB": ("no data", 0), "O8": ("no signal", 8)}
    assert "phase_centres" not in info                               # shown only when there are some
    write_work_dir(work, phase_centres=True)
    assert view.projects["ts01"].info()["phase_centres"] == [
        {"name": "TARGETB", "reference": "TARGET", "separation_arcsec": 24.1}]


def test_step_statuses_follow_the_events_and_the_step_order(tmp_path):
    """A step still to do before the furthest one started did not apply; a step done before the run (state file)
    shows as such; steps run again count their runs; at a successful end nothing stays to do."""
    work = tmp_path / "ts01"
    write_work_dir(work)
    (work / ".pipeline_state.json").write_text(json.dumps({"steps": {"import_data": {"status": "done",
                                                                                     "seconds": 12.0}}}))
    events = tmp_path / "events.jsonl"
    now = time.time()
    lines = [{"t": now, "project": "ts01", "ev": "run_start", "work_dir": str(work), "pid": os.getpid()},
             {"t": now, "project": "ts01", "ev": "step_skip", "step": "import_data"},
             {"t": now, "project": "ts01", "ev": "step_start", "step": "fringefit"},
             {"t": now + 5, "project": "ts01", "ev": "step_done", "step": "fringefit", "seconds": 5.0},
             {"t": now + 5, "project": "ts01", "ev": "step_start", "step": "apply"},
             {"t": now + 6, "project": "ts01", "ev": "step_done", "step": "apply", "seconds": 1.0},
             {"t": now + 6, "project": "ts01", "ev": "step_start", "step": "apply"},
             {"t": now + 7, "project": "ts01", "ev": "progress", "id": "1", "step": "apply",
              "description": "applying", "done": 2, "total": 5},
             {"t": now + 7, "project": "ts01", "ev": "log", "step": "", "level": "WARNING",
              "message": "ts01: a warning between two lines"}]
    events.write_text("".join(json.dumps(e) + "\n" for e in lines))
    view = RunView(events=events)
    view.poll()
    project = view.projects["ts01"]
    steps = project.steps
    assert steps["import_data"].status == EARLIER and steps["import_data"].seconds == 12.0
    assert steps["fringefit"].status == DONE and steps["bandpass"].status == NOT_NEEDED
    assert steps["apply"].status == RUNNING and steps["apply"].runs == 2 and steps["apply"].progress
    assert steps["apply"].warnings == ["ts01: a warning between two lines"]
    assert steps["second_pass"].status == PENDING and steps["selfcal_"].status == PENDING
    assert project.status == "running" and [s.name for s in project.running_steps()] == ["apply"]
    with events.open("a") as handle:
        handle.write(json.dumps({"t": now + 8, "project": "ts01", "ev": "step_start", "step": "selfcal_3C84"}) + "\n")
        handle.write(json.dumps({"t": now + 9, "project": "ts01", "ev": "step_failed", "step": "selfcal_3C84",
                                 "error": "difmap died"}) + "\n")
        handle.write(json.dumps({"t": now + 9, "project": "ts01", "ev": "run_end", "ok": False,
                                 "exit_code": 1}) + "\n")
    assert view.poll()
    assert steps["selfcal_3C84"].status == FAILED and steps["selfcal_3C84"].error == "difmap died"
    assert steps["selfcal_"].status == NOT_NEEDED                    # the placeholder gives way to the real card
    assert steps["apply"].status == FAILED and project.status == "failed"
    assert steps["final_plots"].status == "not run"


def test_a_rewritten_events_file_starts_the_run_over(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps({"t": 1, "project": "ts01", "ev": "step_start", "step": "fringefit"}) + "\n")
    view = RunView(events=events)
    view.poll()
    assert view.projects["ts01"].steps["fringefit"].status == RUNNING
    events.write_text(json.dumps({"t": 2, "project": "ts01", "ev": "run_start", "pid": os.getpid()}) + "\n")
    view.poll()
    assert view.projects["ts01"].steps["fringefit"].status == PENDING


def test_products_are_listed_once_written(tmp_path):
    work = tmp_path / "ts01"
    write_work_dir(work)
    for name in ("html/index.html", "ts01.ipynb", "summary.md", "calibrated_data/ts01_target_TARGET.uvfits",
                 "images/ts01_target_TARGET.robust0.fits", "images/ts01_target_TARGET.robust2.fits",
                 "images/ts01_fringefinder_3C84.robust0.fits", "images/ts01_fringefinder_3C84.robust2.fits"):
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text("x" * 10)
    (work / "ts01.mms").mkdir()
    (work / "ts01.mms" / "table.f0").write_text("x" * 2000)
    view = RunView(work_dirs=[work])
    rows = {what: (paths, note) for what, paths, note in view.projects["ts01"].products()}
    assert rows["Overview, to open in a browser"][0] == [work / "html/index.html"]
    assert rows["Notebook, for a manual inspection"][1] == "jupyter lab ts01.ipynb"
    assert rows["Calibrated data, every source"] == ([work / "ts01.mms"], "2.0 kB")
    assert len(rows["Images, FITS"][0]) == 4
    from vlbipy.tui import products_table
    console = Console(width=160, record=True)
    console.print(products_table(view.projects["ts01"]))
    text = console.export_text()
    assert "images/{ts01_fringefinder_3C84, ts01_target_TARGET} × {robust0, robust2}.fits" in text
    assert (work / "html/index.html").resolve().as_uri() in text


def test_every_step_has_a_title_a_description_and_a_section():
    for step in STEP_ORDER:
        title, text = step_info(step)
        assert title and text, step
    assert step_info("selfcal_3C84")[0] == "Self-calibration · 3C84"
    assert section_of("clean_TARGET") == section_of("selfcal_3C84") > section_of("split") > section_of("fringefit")
    assert (band_of(1.6e9), band_of(4.9e9), band_of(22e9)) == ("L", "C", "K")


# -- the display --

def shown(widget) -> str:
    """The text a Static shows."""
    console = Console(width=200, record=True, file=io.StringIO())
    console.print(widget.content)
    return console.export_text()


def run_app(app, check, actions=(), size=(180, 50)):
    """Run ``app`` headless, press ``actions``, then call ``check(app)`` while it still runs."""
    async def main():
        async with app.run_test(size=size) as pilot:
            await pilot.pause(0.3)
            for key in actions:
                await pilot.press(key)
                await pilot.pause(0.2)
            check(app)
    asyncio.run(main())


def test_the_display_shows_cards_info_and_products(tmp_path):
    from textual.widgets import Static
    from vlbipy.tui import MonitorApp, StepCard
    work = tmp_path / "ts01"
    write_work_dir(work, phase_centres=True)
    (work / "ts01.ipynb").write_text("{}")
    events = work / live.LIVE_FILENAME
    now = time.time()
    lines = [{"t": now, "project": "ts01", "ev": "run_start", "work_dir": str(work), "pid": os.getpid()},
             {"t": now, "project": "ts01", "ev": "step_start", "step": "import_data"},
             {"t": now, "project": "ts01", "ev": "progress", "id": "1", "step": "import_data",
              "description": "reading IDI", "done": 3, "total": 10}]
    events.write_text("".join(json.dumps(e) + "\n" for e in lines))

    def running(app):
        cards = {card.step_name: card for card in app.query(StepCard)}
        assert "Import" in str(cards["import_data"].border_title)
        assert "running" in str(cards["import_data"].border_subtitle)
        assert cards["fringefit"].display and "to do" in str(cards["fringefit"].border_subtitle)
        info = shown(app.query_one("#info-body", Static))
        assert "EVN" in info and "Phase centres" in info and "TARGETB" in info and "2048 Mb/s" in info
        assert not app.query_one("#products").has_class("-shown")          # nothing to list while it runs
    run_app(MonitorApp(RunView(work_dirs=[work])), running)
    with events.open("a") as handle:
        handle.write(json.dumps({"t": now + 1, "project": "ts01", "ev": "step_done", "step": "import_data",
                                 "seconds": 1.0}) + "\n")
        handle.write(json.dumps({"t": now + 1, "project": "ts01", "ev": "step_start", "step": "split"}) + "\n")
        handle.write(json.dumps({"t": now + 2, "project": "ts01", "ev": "run_end", "ok": True,
                                 "exit_code": 0}) + "\n")

    def finished(app):
        cards = {card.step_name: card for card in app.query(StepCard)}
        assert not cards["fringefit"].display                              # not needed: hidden
        assert app.query_one("#products").has_class("-shown")
        assert "ts01.ipynb" in shown(app.query_one("#products", Static))

    def everything(app):
        cards = {card.step_name: card for card in app.query(StepCard)}
        assert cards["fringefit"].display                                  # "a" shows the steps not needed too
    run_app(MonitorApp(RunView(work_dirs=[work])), finished)
    run_app(MonitorApp(RunView(work_dirs=[work])), everything, actions=["a"])


def test_quitting_a_running_pipeline_asks_first(tmp_path):
    """With the pipeline still running, q asks whether to leave it running or stop it."""
    from vlbipy.tui import ConfirmQuit, MonitorApp
    work = tmp_path / "ts01"
    write_work_dir(work)
    (work / live.LIVE_FILENAME).write_text(json.dumps({"t": time.time(), "project": "ts01", "ev": "run_start",
                                                       "work_dir": str(work), "pid": os.getpid()}) + "\n")

    async def main():
        app = MonitorApp(RunView(work_dirs=[work]))
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause(0.2)
            await pilot.press("q")
            await pilot.pause(0.2)
            assert isinstance(app.screen, ConfirmQuit)
            await pilot.click("#detach")
            await pilot.pause(0.2)
        return app
    app = asyncio.run(main())
    assert app.outcome == "detached"


def test_the_pipeline_records_its_run_for_the_display(tmp_path, monkeypatch):
    """``vlbipy pipeline`` (dummy backend) writes the events file of its project: every step it ran, then the end."""
    from vlbipy.cli import main
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f'[global]\nwork_dir = "{tmp_path / "TS01"}"\n')
    assert main(["pipeline", "-p", "TS01", "--backend", "dummy", "-t", "SRC", "--phasecal", "CAL",
                 "--fringe-finder", "FF", "--config", str(cfg)]) == 0
    events = events_of(tmp_path / "TS01" / live.LIVE_FILENAME)
    assert events[0]["ev"] == "run_start" and events[-1] == {**events[-1], "ev": "run_end", "exit_code": 0}
    started = [e["step"] for e in events if e["ev"] == "step_start"]
    assert started[0] == "import_data" and "split" in started and any(s.startswith("clean_") for s in started)
    view = RunView(work_dirs=[tmp_path / "TS01"])
    view.poll()
    assert view.projects["TS01"].status == "finished"
    assert not live.enabled()


def test_the_tui_option_hands_the_rest_of_the_command_to_the_display(monkeypatch):
    import vlbipy.tui
    from vlbipy.cli import main
    seen = {}
    monkeypatch.setattr(vlbipy.tui, "run_pipeline", lambda argv: seen.setdefault("argv", argv) and 0)
    main(["pipeline", "-p", "TS01", "--backend", "dummy", "--tui", "-t", "SRC"])
    assert seen["argv"] == ["pipeline", "-p", "TS01", "--backend", "dummy", "-t", "SRC"]


def test_monitor_refuses_a_missing_directory(tmp_path):
    from vlbipy.cli import main
    assert main(["monitor", str(tmp_path / "nowhere")]) == 1


def test_the_tui_runs_the_pipeline_in_a_process_of_its_own(tmp_path, monkeypatch, capsys):
    """``vlbipy pipeline --tui``: the pipeline runs as a child process that writes the display's events file; when it
    ends, the files it made are listed on the terminal."""
    import vlbipy.tui as tui
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    monkeypatch.setenv("VLBIPY_SYSTEMD_SCOPE", "0")
    seen = {}

    def run(app):                                     # instead of drawing: wait for the pipeline, read what it wrote
        app.process.wait(timeout=120)
        app.view.poll()
        seen["projects"] = {code: p.status for code, p in app.view.projects.items()}
    monkeypatch.setattr(tui.MonitorApp, "run", run)
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f'[global]\nwork_dir = "{tmp_path / "TS01"}"\n')
    code = tui.run_pipeline(["pipeline", "-p", "TS01", "--backend", "dummy", "-t", "SRC", "--phasecal", "CAL",
                             "--fringe-finder", "FF", "--config", str(cfg)])
    assert code == 0 and seen["projects"] == {"TS01": "finished"}
    assert "TS01: the run finished" in capsys.readouterr().out
