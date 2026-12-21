"""A terminal display of a pipeline run: ``vlbipy pipeline --tui`` and ``vlbipy monitor``.

The run's steps are cards (multiple columns, scrolling), each with its title, what it does, a progress bar while
it runs and the warnings or error it left. A column on the right describes the observation as the pipeline learns
it: experiment and network, date, band, bit rate, sources and their roles, the antennas and their subbands, phase
centres. When the run ends, a panel at the bottom lists what it produced. Everything comes from the files the run
writes (:mod:`vlbipy.runview`), so ``vlbipy monitor`` follows a run started anywhere, or shows one that ended.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from rich.console import Group
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from .runview import (DONE, EARLIER, FAILED, NOT_NEEDED, NOT_RUN, PENDING, RUNNING, SECTIONS, ProjectView, RunView,
                      StepView, format_seconds, format_size)

try:
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, ItemGrid, Vertical, VerticalScroll
    from textual.screen import ModalScreen
    from textual.widget import Widget
    from textual.widgets import Button, Footer, Header, Label, Static
except ImportError:                                    # pragma: no cover - textual is a dependency
    App = None

#: Seconds between two looks at the run's files.
POLL_SECONDS = 0.5

ICONS = {PENDING: ("○", "grey50"), RUNNING: ("●", "bold cyan"), DONE: ("✓", "bold green"),
         EARLIER: ("✓", "green"), FAILED: ("✗", "bold red"), NOT_NEEDED: ("–", "grey42"), NOT_RUN: ("–", "grey42")}
STATUS_TEXT = {PENDING: "to do", RUNNING: "running", DONE: "done", EARLIER: "done in an earlier run",
               FAILED: "failed", NOT_NEEDED: "not needed", NOT_RUN: "not run"}
ROLE_STYLE = {"fringe finder": "magenta", "flux calibrator": "magenta", "polarization calibrator": "magenta",
              "phase calibrator": "cyan", "check source": "yellow", "target": "bold green"}


# -- what is drawn (plain rich renderables: the tests read them without a terminal) --

def card_body(step: StepView, width: int = 40, project_code: str = "") -> Group:
    """The inside of a step's card."""
    parts: list = []
    if step.description:
        parts.append(Text(step.description, style="grey70"))
    for bar in list(step.progress.values())[:2]:
        total, done = bar.get("total"), float(bar.get("done") or 0)
        if total:
            count = (f"{format_size(done)} / {format_size(total)}" if bar.get("unit") == "bytes"
                     else f"{done:.0f}/{total:.0f}")
        else:
            count = format_size(done) if bar.get("unit") == "bytes" else ""
        line = Table.grid(expand=True)
        line.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        line.add_column(no_wrap=True, justify="right")
        line.add_row(Text(str(bar.get("description") or ""), style="cyan"), Text(" " + count, style="bold cyan"))
        parts.append(line)
        holder = Table.grid(expand=True)                   # a bar alone does not end its line
        holder.add_column(ratio=1)
        holder.add_row(ProgressBar(total=float(total), completed=done) if total else
                       ProgressBar(total=None, completed=0, pulse=True))
        parts.append(holder)
    if step.status == RUNNING and step.activity:
        parts.append(Text(step.activity, style="italic grey62", overflow="ellipsis", no_wrap=True))
    if step.error:
        parts.append(Text("✗ " + _short(step.error, project_code, 4 * max(20, width - 4)), style="red"))
    for message in step.warnings[-2:]:
        parts.append(Text("⚠ " + _short(message, project_code, 2 * max(20, width - 4)), style="yellow"))
    if len(step.warnings) > 2:
        parts.append(Text(f"  … {len(step.warnings) - 2} more warning(s): see summary.md", style="yellow"))
    return Group(*parts)


def _short(message: str, project_code: str, limit: int) -> str:
    """A warning without its project prefix, cut to ``limit`` characters (two lines of a card)."""
    if project_code and message.lower().startswith(project_code.lower() + ": "):
        message = message[len(project_code) + 2:]
    for prefix in ("ANOMALY: ", "AI pre-diagnostic: "):
        message = message.replace(prefix, "", 1) if message.startswith(prefix) else message
    return message if len(message) <= limit else message[:limit - 1].rstrip() + "…"


def card_titles(step: StepView) -> tuple[str, str]:
    """(border title, border subtitle) of a card, in Textual markup."""
    icon, style = ICONS[step.status]
    again = f" ×{step.runs}" if step.runs > 1 else ""
    title = f"[{style}]{icon}[/] [b]{_escape(step.title)}[/]{again}"
    if step.status == RUNNING:
        elapsed = time.time() - step.started if step.started else None
        subtitle = f"running {format_seconds(elapsed)}"
    elif step.status in (DONE, EARLIER, FAILED) and step.seconds is not None:
        subtitle = f"{STATUS_TEXT[step.status]} · {format_seconds(step.seconds)}"
    else:
        subtitle = STATUS_TEXT[step.status]
    if step.warnings:
        subtitle = f"[yellow]⚠ {len(step.warnings)}[/] · " + subtitle
    return title, subtitle


def info_panel(project: ProjectView) -> Group:
    """The column describing the observation."""
    info = project.info()
    parts: list = []
    head = Text(info["code"], style="bold")
    if info.get("network"):
        head.append(f"  ({info['network']})", style="bold cyan")
    parts.append(head)
    if info.get("date"):
        line = info["date"] + (f" · {info['time']}" if info.get("time") else "")
        if info.get("hours"):
            line += f" · {info['hours']:.1f} h"
        parts.append(Text(line, style="grey70"))
    if "band" in info:
        parts.append(Text.assemble(("Band ", "grey70"), (f"{info['band']}", "bold"),
                                   f"  {info['freq_ghz']:.3f} GHz  ({_wavelength(info['wavelength_cm'])})"))
    if info.get("bitrate_mbps"):
        parts.append(Text.assemble(("Bit rate ", "grey70"), (f"{info['bitrate_mbps']:.0f} Mb/s", "bold"),
                                   (f"  ({info['n_pol']} pol., 2 bit)", "grey50")))
    if info.get("bandwidth_mhz"):
        n = info.get("n_subbands") or 0
        each = info["bandwidth_mhz"] / n if n else info["bandwidth_mhz"]
        line = f"{n} subbands × {each:g} MHz" if n else f"{info['bandwidth_mhz']:g} MHz"
        if info.get("n_channels"):
            line += f" · {info['n_channels']} channels each"
        parts.append(Text(line, style="grey70"))
    if "band" not in info:
        parts.append(Text("The observation is described once the data are imported.", style="italic grey50"))

    sources = info.get("sources") or []
    if sources:
        parts.append(Text(""))
        parts.append(Text(f"Sources ({len(sources)})", style="bold underline"))
        table = Table.grid(padding=(0, 1))
        table.add_column(no_wrap=True)
        table.add_column(no_wrap=True)
        table.add_column(justify="right", style="grey50")
        for source in sources:
            role = source["role"] or "not used"
            table.add_row(source["name"], Text(role, style=ROLE_STYLE.get(source["role"], "grey50")),
                          (f"{source['scans']} scan" + ("s" if source["scans"] != 1 else ""))
                          if source.get("scans") else "")
        parts.append(table)

    centres = info.get("phase_centres")
    if centres:
        parts.append(Text(""))
        parts.append(Text(f"Phase centres ({len(centres)} more)", style="bold underline"))
        for centre in centres:
            sep = centre.get("separation_arcsec")
            parts.append(Text.assemble(f"{centre['name']}", ("  " + (f"{_angle(sep)} from " if sep is not None
                                                                       else "around ") + centre["reference"],
                                                                "grey50")))

    antennas = info.get("antennas") or []
    if antennas:
        with_data = sum(a["status"] == "ok" for a in antennas)
        parts.append(Text(""))
        parts.append(Text(f"Antennas ({with_data} of {len(antennas)} with data)", style="bold underline"))
        n_sub = max([info.get("n_subbands") or 0] + [max(a["subbands"]) + 1 for a in antennas if a["subbands"]])
        table = Table.grid(padding=(0, 1))
        table.add_column(no_wrap=True)
        table.add_column(no_wrap=True)
        table.add_column(no_wrap=True, justify="right")
        for ant in antennas:
            if ant["status"] == "no data":
                table.add_row(Text(ant["name"], style="grey50"), Text("·" * n_sub, style="grey42"),
                              Text("no data", style="red"))
                continue
            blocks = Text()
            for i in range(n_sub):
                blocks.append("■" if i in ant["subbands"] else "□", style="green" if i in ant["subbands"] else "grey42")
            note = f"{len(ant['subbands'])}/{n_sub}"
            if ant["status"] == "no signal":
                note_text = Text("no signal", style="red")
            elif ant.get("flagged") is not None:
                note_text = Text(f"{note}  {ant['flagged'] * 100:3.0f}% fl.",
                                 style="yellow" if ant["flagged"] > 0.5 else "grey62")
            else:
                note_text = Text(note, style="grey62")
            table.add_row(ant["name"], blocks, note_text)
        parts.append(table)
        if info.get("flagged") is not None:
            parts.append(Text(f"Flagged so far: {info['flagged'] * 100:.1f}% of the data", style="grey62"))
    return Group(*parts)


def products_table(project: ProjectView) -> Group:
    """The files the run produced, for the panel at the bottom (and the terminal after the display closes)."""
    work = project.work_dir
    table = Table(show_header=False, box=None, padding=(0, 1), expand=True)
    table.add_column(style="bold", no_wrap=True)
    table.add_column(overflow="fold", ratio=1)
    table.add_column(style="grey62", no_wrap=True, justify="right")
    rows = project.products()
    for what, paths, note in rows:
        if paths[0].suffix == ".html":
            shown = Text(paths[0].resolve().as_uri(), style="underline")
        elif len(paths) == 1:
            shown = Text(_relative(paths[0], work))
        elif paths[0].suffix == ".fits" and all(p.stem.count(".") for p in paths):
            shown = Text(_variants(paths, work))
        else:
            folder = _relative(paths[0].parent, work)
            names = [p.name for p in paths]
            prefix = os.path.commonprefix(names)
            prefix = prefix[:prefix.rfind("_") + 1] if "_" in prefix else ""
            shown = Text((f"{folder}/" if folder not in ("", ".") else "") + prefix + "{"
                         + ", ".join(n[len(prefix):] for n in names) + "}")
        table.add_row(what, shown, note)
    if not rows:
        table.add_row("", Text("Nothing produced yet.", style="italic grey50"), "")
    head = Text.assemble(("Files of the run", "bold green"), (f" in {work}" if work else "", "grey62"))
    return Group(head, table)


def _variants(paths: list[Path], work: Optional[Path]) -> str:
    """``images/{a, b} × {robust0, robust2}`` for every image of every source, else the names."""
    pairs = [p.stem.rsplit(".", 1) for p in paths]
    names = list(dict.fromkeys(a for a, _ in pairs))
    kinds = list(dict.fromkeys(b for _, b in pairs))
    folder = _relative(paths[0].parent, work)
    if len(pairs) != len(names) * len(kinds):
        return f"{folder}/" + ", ".join(p.name for p in paths)
    return f"{folder}/{{{', '.join(names)}}} × {{{', '.join(kinds)}}}.fits"


def _relative(path: Path, work: Optional[Path]) -> str:
    try:
        return str(path.relative_to(work)) if work else str(path)
    except ValueError:
        return str(path)


def _wavelength(cm: float) -> str:
    return f"{cm:.1f} cm" if cm >= 1 else f"{cm * 10:.1f} mm"


def _angle(arcsec: float) -> str:
    return f"{arcsec:.1f}″" if arcsec < 60 else f"{arcsec / 60:.1f}′"


def _escape(text: str) -> str:
    return text.replace("[", r"\[")


# -- the application --

if App is not None:

    class StepCard(Static):
        """One step."""

        def __init__(self, step: StepView) -> None:
            super().__init__(classes="card")
            self.step_name = step.name
            self._signature: Optional[tuple] = None

        def show(self, step: StepView, show_all: bool, project_code: str = "") -> bool:
            """Draw ``step`` if it changed; False when it is hidden."""
            hidden = step.status in (NOT_NEEDED, NOT_RUN) and not show_all
            self.display = not hidden
            signature = step.signature() + (self.size.width,)
            if signature == self._signature:
                return not hidden
            self._signature = signature
            for status in ICONS:
                self.set_class(step.status == status, "-" + status.replace(" ", "-"))
            self.border_title, self.border_subtitle = card_titles(step)
            self.update(card_body(step, self.size.width or 40, project_code))
            return not hidden

    class ConfirmQuit(ModalScreen[str]):
        """Leaving while the pipeline runs: let it go on, stop it, or stay."""

        BINDINGS = [Binding("escape", "dismiss('stay')", "Stay")]

        def __init__(self, can_stop: bool) -> None:
            super().__init__()
            self.can_stop = can_stop

        def compose(self) -> ComposeResult:
            with Vertical(id="dialog"):
                yield Label("The pipeline is still running.", id="question")
                yield Label("Leave it running and follow it again later with `vlbipy monitor`, or stop it?",
                            classes="hint")
                with Horizontal(id="buttons"):
                    yield Button("Leave it running", id="detach", variant="primary")
                    if self.can_stop:
                        yield Button("Stop the pipeline", id="stop", variant="error")
                    yield Button("Stay", id="stay")

        def on_button_pressed(self, event: Button.Pressed) -> None:
            self.dismiss(event.button.id)

    class MonitorApp(App):
        """Follow a run: ``process`` is the pipeline when this display started it."""

        TITLE = "vlbipy"
        CSS = """
        Screen { layout: vertical; }
        #main { height: 1fr; }
        #cards { width: 1fr; padding: 0 1; }
        #info { width: 48; border-left: solid $primary-darken-2; padding: 0 1; }
        .section { margin: 1 0 0 0; text-style: bold; color: $text-accent; }
        ItemGrid { grid-gutter: 0 1; height: auto; }
        .card { border: round $panel-lighten-2; padding: 0 1; height: auto; min-height: 5; }
        .card.-running { border: round $accent; }
        .card.-done { border: round $success-darken-1; }
        .card.-earlier { border: round $success-darken-3; }
        .card.-failed { border: round $error; }
        .card.-not-needed, .card.-not-run { border: round $panel; color: $text-disabled; }
        #status { height: 1; padding: 0 1; background: $panel; }
        #products { height: auto; max-height: 40%; border-top: heavy $success; padding: 0 1; display: none; }
        #products.-shown { display: block; }
        ConfirmQuit { align: center middle; }
        #dialog { width: 70; height: auto; border: thick $warning; background: $surface; padding: 1 2; }
        #buttons { height: auto; margin-top: 1; }
        #buttons Button { margin-right: 1; }
        """
        BINDINGS = [
            Binding("q", "quit_view", "Quit"),
            Binding("a", "toggle_all", "All steps"),
            Binding("f", "toggle_follow", "Follow"),
            Binding("n", "next_project", "Next project"),
            Binding("s", "stop", "Stop run"),
        ]

        def __init__(self, view: RunView, process: Optional[subprocess.Popen] = None,
                     console_log: Optional[Path] = None) -> None:
            super().__init__()
            self.view = view
            self.process = process
            self.console_log = console_log
            self.show_all = False
            self.follow = True
            self.current = 0
            self.outcome = "finished"                    # or "detached", "stopped"
            self._cards: dict[str, StepCard] = {}
            self._grids: dict[int, ItemGrid] = {}
            # The widgets the updates change, kept from compose: a timer that fires while the screen is being built
            # or taken down finds them all the same (queried, they were not there yet under a loaded machine).
            self._labels: dict[int, Label] = {}
            self._widgets: dict[str, Widget] = {}
            self._project_shown: Optional[str] = None
            self._last_running: Optional[str] = None
            self._stopping_since: Optional[float] = None

        # layout
        def compose(self) -> ComposeResult:
            yield Header(show_clock=True)
            with Horizontal(id="main"):
                with self._keep(VerticalScroll(id="cards")):
                    for index, (title, _) in enumerate(SECTIONS):
                        label = self._labels[index] = Label(title, classes="section", id=f"section-{index}")
                        yield label
                        grid = ItemGrid(min_column_width=38, id=f"grid-{index}")
                        self._grids[index] = grid
                        yield grid
                info = self._widgets["info-body"] = Static(id="info-body")
                yield VerticalScroll(info, id="info")
            yield self._keep(Static(id="products"))
            yield self._keep(Static(id="status"))
            yield Footer()

        def _keep(self, widget: Widget) -> Widget:
            """``widget``, kept by its id for the updates."""
            self._widgets[widget.id] = widget
            return widget

        def on_mount(self) -> None:
            self.refresh_view()
            self.set_interval(POLL_SECONDS, self.refresh_view)

        # updates
        @property
        def project(self) -> Optional[ProjectView]:
            projects = list(self.view.projects.values())
            return projects[self.current % len(projects)] if projects else None

        def refresh_view(self) -> None:
            self.view.poll()
            project = self.project
            if project is None:
                self.sub_title = "starting the pipeline…"
                self._status_line(None)
                return
            if self._project_shown != project.code:
                for card in self._cards.values():
                    card.remove()
                self._cards.clear()
                self._project_shown = project.code
            self._draw_cards(project)
            self._widgets["info-body"].update(info_panel(project))
            self._status_line(project)
            products = self._widgets["products"]
            ended = project.finished or (self.process is not None and self.process.poll() is not None)
            if ended:
                products.update(products_table(project))
            products.set_class(ended, "-shown")

        def _draw_cards(self, project: ProjectView) -> None:
            shown_in: dict[int, int] = {}
            for section, step in project.ordered_steps():
                card = self._cards.get(step.name)
                if card is None:
                    card = self._cards[step.name] = StepCard(step)
                    self._mount_in_order(project, section, card)
                if card.show(step, self.show_all, project.code):
                    shown_in[section] = shown_in.get(section, 0) + 1
            for index in self._grids:
                self._labels[index].display = shown_in.get(index, 0) > 0
                self._grids[index].display = shown_in.get(index, 0) > 0
            running = project.running_steps()
            if running and self.follow and running[-1].name != self._last_running:
                self._last_running = running[-1].name
                card = self._cards.get(running[-1].name)
                if card is not None:
                    self.call_after_refresh(self._widgets["cards"].scroll_to_widget, card, animate=False)

        def _mount_in_order(self, project: ProjectView, section: int, card: StepCard) -> None:
            grid = self._grids[section]
            order = [s.name for sec, s in project.ordered_steps() if sec == section]
            later = [self._cards[n] for n in order[order.index(card.step_name) + 1:]
                     if n in self._cards and self._cards[n].parent is grid]
            if later:
                grid.mount(card, before=later[0])
            else:
                grid.mount(card)

        def _status_line(self, project: Optional[ProjectView]) -> None:
            status = self._widgets["status"]
            process_state = None
            if self.process is not None and self.process.poll() is not None:
                process_state = self.process.returncode
            if project is None:
                if process_state is not None:
                    status.update(Text(f"The pipeline ended (exit code {process_state}) before it started a "
                                       f"run: {self._console_tail()}", style="red"))
                return
            state = project.status
            names = ", ".join(s.title for s in project.running_steps()) or "—"
            elapsed = format_seconds((project.ended or time.time()) - project.started) if project.started else ""
            projects = list(self.view.projects)
            which = f" ({self.current % len(projects) + 1}/{len(projects)}, n: next)" if len(projects) > 1 else ""
            self.title = f"vlbipy · {project.code.upper()}{which}"
            if state == "running":
                self.sub_title = f"running · {elapsed}"
                line = Text.assemble(("Now: ", "bold cyan"), names)
                if project.last_message:
                    line.append("  ·  " + project.last_message, style="grey62")
            elif state == "finished":
                self.sub_title = f"finished in {elapsed}" if elapsed else "finished"
                line = Text.assemble(("✓ The run finished", "bold green"),
                                     (f" in {elapsed}" if elapsed else "", ""),
                                     (f" with {project.n_warnings} warning(s): see summary.md" if project.n_warnings
                                      else "", "yellow"))
            elif state in ("failed", "interrupted", "stopped"):
                self.sub_title = state
                failed = [s for s in project.steps.values() if s.status == FAILED]
                line = Text(f"✗ The run {state}" + (f" in {failed[-1].title}: {failed[-1].error}" if failed else
                                                    "") + ("  (the run log is in logs/)"), style="bold red")
            else:
                self.sub_title = state
                line = Text("Waiting for the pipeline…", style="grey62")
            if self._stopping_since is not None and self.process is not None and self.process.poll() is None:
                line = Text("Stopping the pipeline…", style="bold yellow")
                if time.time() - self._stopping_since > 20:
                    self._signal(signal.SIGTERM)
            status.update(line)

        def _console_tail(self) -> str:
            if self.console_log is None or not self.console_log.exists():
                return ""
            lines = [ln for ln in self.console_log.read_text(errors="replace").splitlines() if ln.strip()]
            return lines[-1][-200:] if lines else ""

        # actions
        def action_toggle_all(self) -> None:
            self.show_all = not self.show_all
            for card in self._cards.values():
                card._signature = None
            self.notify("Showing every step" if self.show_all else "Hiding the steps this run does not need",
                        timeout=2)
            self.refresh_view()

        def action_toggle_follow(self) -> None:
            self.follow = not self.follow
            self._last_running = None
            self.notify("Following the running step" if self.follow else "Not following the running step",
                        timeout=2)

        def action_next_project(self) -> None:
            if len(self.view.projects) > 1:
                self.current += 1
                self.refresh_view()

        def _pipeline_running(self) -> bool:
            if self.process is not None:
                return self.process.poll() is None
            project = self.project
            return project is not None and project.status == "running"

        def _can_stop(self) -> bool:
            return self.process is not None or (self.project is not None and bool(self.project.pid))

        def action_stop(self) -> None:
            if not self._pipeline_running():
                self.notify("The pipeline is not running.", timeout=2)
                return

            def answer(choice: Optional[str]) -> None:
                if choice == "stop":
                    self._stop()
                elif choice == "detach":
                    self.outcome = "detached"
                    self.exit()
            self.push_screen(ConfirmQuit(self._can_stop()), answer)

        def action_quit_view(self) -> None:
            if self._pipeline_running():
                self.action_stop()
            else:
                self.exit()

        def _stop(self) -> None:
            self.outcome = "stopped"
            self._stopping_since = time.time()
            self._signal(signal.SIGINT)
            self.notify("Stopping the pipeline: the step that runs is interrupted.", timeout=4)

        def _signal(self, number: int) -> None:
            try:
                if self.process is not None:
                    os.killpg(self.process.pid, number)
                elif self.project is not None and self.project.pid:
                    os.kill(int(self.project.pid), number)
            except (ProcessLookupError, PermissionError):
                pass


def _require_textual() -> None:
    if App is None:
        raise RuntimeError("the terminal display needs textual: pip install textual")


def print_products(view: RunView) -> None:
    """The files of every project, on the terminal (after the display closes)."""
    from rich.console import Console
    console = Console()
    for project in view.projects.values():
        console.print(Text(f"{project.code.upper()}: the run {project.status}", style="bold"))
        if project.products():
            console.print(products_table(project))


def monitor(work_dirs: list) -> int:
    """``vlbipy monitor``: follow (or look back at) the runs of ``work_dirs``."""
    _require_textual()
    view = RunView(work_dirs=[Path(w) for w in work_dirs])
    app = MonitorApp(view)
    app.run()
    if app.outcome != "detached":
        print_products(view)
    return 0


def run_pipeline(argv: list[str]) -> int:
    """``vlbipy pipeline --tui``: run the pipeline (``argv`` without ``--tui``) in a process of its own and follow it.

    The pipeline goes on when the display is closed with "leave it running"; its console output goes to a file
    (the run log in ``<work_dir>/logs`` has everything).
    """
    _require_textual()
    folder = Path(tempfile.mkdtemp(prefix="vlbipy-tui-"))
    events, console_log = folder / "events.jsonl", folder / "console.log"
    events.touch()
    env = dict(os.environ, VLBIPY_LIVE_FILE=str(events))
    with open(console_log, "wb") as out:
        process = subprocess.Popen([sys.executable, "-m", "vlbipy.cli", *argv], stdout=out, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    view = RunView(events=events)
    app = MonitorApp(view, process=process, console_log=console_log)
    app.run()
    if app.outcome == "detached" and process.poll() is None:
        dirs = " ".join(str(p.work_dir) for p in view.projects.values() if p.work_dir)
        print(f"The pipeline goes on (process {process.pid}). Follow it again with: vlbipy monitor {dirs}")
        return 0
    if app.outcome == "stopped":
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
    code = process.wait()
    view.poll()
    print_products(view)
    if code != 0:
        tail = console_log.read_text(errors="replace").splitlines()[-15:]
        print("\n".join(tail))
        print(f"The pipeline ended with exit code {code}; its console output: {console_log}")
    return code
