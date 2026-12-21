"""Command-line interface for vlbipy (thin wrapper over :class:`VLBIObs`).

One subcommand per stage, each a thin translation of flags into :class:`~vlbipy.vlbiobs.VLBIObs` calls::

    vlbipy pipeline -p rsm07 -t 3C395 --phasecal J1848+3219 --fringe-finder 3C345   # the whole reduction
    vlbipy pipeline -p rsm07 --from-step bandpass --to-step apply                     # part of it
    vlbipy calibrate fringefit -p rsm07                                               # one step
    vlbipy export -p rsm07                                                            # UVFITS of every source

``vlbipy -p rsm07 ...`` (no subcommand) is ``vlbipy pipeline ...``, and ``run`` is another name for ``pipeline``.

The help has two levels: ``vlbipy COMMAND -h`` shows the options most runs need, ``--help-all`` every one.
"""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Optional

from rich_argparse import RawDescriptionRichHelpFormatter, RichHelpFormatter

from . import live
from ._version import __version__
from .logging_utils import capture_python_warnings, configure_logging, get_logger
from .models import CalTable
from .registry import get_backend
from .vlbiobs import VLBIObs

logger = get_logger()


class _Formatter(RichHelpFormatter):
    """The help of a command: group titles and text as written (``[imaging]`` is not markup)."""
    group_name_formatter = str
    help_markup = False
    text_markup = False


class _MainFormatter(RawDescriptionRichHelpFormatter):
    """``vlbipy -h``: the description (the commands and examples) as written."""
    group_name_formatter = str
    help_markup = False
    text_markup = False

#: Steps of ``vlbipy calibrate`` (methods of ``obs.calibrate``), in pipeline order.
CALIBRATE_STEPS: list[str] = ["a_priori", "scan_snr", "instrumental", "initial_calibration", "fringefit", "bandpass",
                              "apply", "second_pass", "scalar_bandpass", "reweight", "write_corrected"]

#: Steps of ``vlbipy flag`` (methods of ``obs.flag``; ``smart-outliers`` is ``smart_outliers``), in pipeline order.
FLAG_STEPS: list[str] = ["apriori", "autocorr", "tsys_excess", "quack", "initial", "tfcrop", "weak_polarizations",
                         "edges", "aoflagger", "outliers", "smart-outliers", "phaseref_gaps"]

#: Plot kinds of ``vlbipy plot`` (methods of ``obs.plot``).
PLOT_KINDS: list[str] = ["caltables", "caltable", "tplot", "uv_coverage", "diagnostic", "elevation",
                         "amp_vs_time", "phase_vs_time", "autocorr", "crosscorr", "scan_snr",
                         "scan_diagnostics", "spectrum", "radplot", "timeseries", "corners",
                         "baseline_corner", "subband_phases", "lightcurve", "final_data"]

#: The subcommands as ``vlbipy -h`` lists them: (group title, [(name, one-line help)]).
COMMAND_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Reduce the data", [
        ("pipeline", "The whole reduction, or part of it; also called 'run'"),
        ("import", "Find or download the raw data and import it"),
        ("flag", "Flagging steps (default: the flagging before calibration)"),
        ("calibrate", "Calibration steps (default: a-priori, instrumental, apply)"),
        ("selfcal", "Self-calibrate the calibrators, their gains to the targets"),
        ("image", "Image the sources (difmapy model fit, components restored)"),
        ("export", "UVFITS of the calibrated data of every source"),
    ]),
    ("Look at the results", [
        ("summary", "Print the observation summary"),
        ("plot", "Diagnostic plots of a project, or of any measurement set"),
        ("report", "Build the HTML overview and summary.md from what is on disk"),
        ("notebook", "Write the reduction notebook (<code>.ipynb)"),
        ("monitor", "Follow a run in a terminal display, or look back at one"),
    ]),
    ("Other tools", [
        ("applycal", "Apply calibration tables to any measurement set"),
        ("combine", "Combine the calibrated epochs of a campaign"),
        ("ai", "AI diagnostics, distribution flagging and the small model"),
        ("skills", "VLBI data-reduction skills for coding agents"),
    ]),
]

#: Every subcommand name (aliases excluded).
COMMANDS: list[str] = [name for _, commands in COMMAND_GROUPS for name, _ in commands]

#: Actions of ``vlbipy skills`` (positional; the first is the default).
SKILLS_ACTIONS: list[str] = ["list", "show", "path", "install"]

#: AI-mode actions selectable via ``vlbipy ai`` (positional).
AI_ACTIONS: list[str] = ["prediagnose", "tsys", "calibrated", "flag", "rules", "train", "predict"]

#: Positional selector per subcommand: attribute name and its valid values.
_SELECTORS: dict[str, tuple[str, list[str]]] = {"calibrate": ("steps", CALIBRATE_STEPS),
                                               "flag": ("steps", FLAG_STEPS),
                                               "plot": ("kinds", PLOT_KINDS),
                                               "ai": ("actions", AI_ACTIONS)}

#: Commands whose short help shows the source roles and the network (the others reuse those of the last run).
_ROLES = {"pipeline", "import", "flag", "calibrate", "combine"}

#: Commands whose short help shows --config.
_CONFIGURED = _ROLES | {"selfcal", "image", "export", "ai"}

_EXAMPLES = """\
Examples:
  vlbipy pipeline -p rsm07 -t 3C395 --phasecal J1848+3219 --fringe-finder 3C345
  vlbipy pipeline -p rsm07 --list-steps      # the steps, and which are done
  vlbipy pipeline -p rsm07 --to-step apply   # stop once a step is done
  vlbipy calibrate fringefit -p rsm07        # one step (--force: again)
  vlbipy export -p rsm07                     # UVFITS of every source

'vlbipy COMMAND -h': the usual options of a command; '--help-all': every one.
"""


def _relocate_selectors(args: argparse.Namespace) -> argparse.Namespace:
    """Move step/kind names that greedy multi-value flags swallowed into the selector.

    ``vlbipy calibrate -p RSM07 bandpass`` parses 'bandpass' into ``-p`` (nargs='+'
    is greedy); any trailing run of valid selector names is moved back where it
    belongs, so selectors work both before and after the common options.
    """
    selector = _SELECTORS.get(args.command)
    if selector is None:
        return args
    attr, valid = selector
    moved: list[str] = []
    for source_attr in ("project", "target", "files"):
        values = getattr(args, source_attr, None) or []
        while len(values) > 1 and values[-1] in valid:
            moved.insert(0, values.pop())
    if moved:
        setattr(args, attr, moved + list(getattr(args, attr, []) or []))
    return args


class _HelpAll(argparse.Action):
    """``--help-all``: the help of the command (``const``; None for vlbipy itself) with every option shown."""

    def __init__(self, option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, const=None, help=None):
        super().__init__(option_strings, dest=dest, default=default, nargs=0, const=const, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        full = build_parser(full=True)
        if self.const is None:
            full.print_help()
            print("\n" + _options_listing(full))
        else:
            _subparsers(full)[self.const].print_help()
        parser.exit()


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """The subcommand parsers of ``parser``, by name (aliases included)."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


class _Options:
    """Adds the options of one subcommand, in groups. An option not in the command's short help (``basic=False``)
    is hidden from ``-h`` (unless ``full``) and named in the line that points to ``--help-all``."""

    def __init__(self, parser: argparse.ArgumentParser, command: str, full: bool) -> None:
        self.parser, self.command, self.full = parser, command, full
        self.hidden: list[str] = []
        self._groups: dict[str, argparse._ArgumentGroup] = {}
        parser.add_argument("--help-all", action=_HelpAll, const=command, help="Show every option of this command")

    def add(self, group: str, *flags: str, basic: bool = True, **kwargs) -> argparse.Action:
        if not basic and not self.full:
            kwargs["help"] = argparse.SUPPRESS
            self.hidden.append(flags[-1])
        if group not in self._groups:
            self._groups[group] = self.parser.add_argument_group(group)
        return self._groups[group].add_argument(*flags, **kwargs)

    def finish(self) -> None:
        """Point to ``--help-all`` when this help leaves options out."""
        if self.hidden and not self.full:
            names = f": {', '.join(self.hidden)}" if len(self.hidden) <= 12 else ""
            self.parser.epilog = f"{len(self.hidden)} more options, shown by 'vlbipy {self.command} --help-all'{names}"


def _project_options(opts: _Options, *, project_required: bool = True) -> None:
    """The options every project command takes: the project and its sources, the raw data, the calibration
    choices, re-running."""
    command = opts.command
    roles = command in _ROLES
    data = command in ("pipeline", "import")
    g = "Project and sources"
    opts.add(g, "-p", "--project", nargs="+", required=project_required, metavar="CODE",
             help="Project code(s); several make a campaign")
    opts.add(g, "-n", "--network", basic=roles, help="VLBI network: EVN (default), VLBA, LBA, or a plugin's")
    opts.add(g, "-t", "--target", nargs="+", metavar="NAME", basic=roles or command == "image",
             help="Source(s) to image" if command == "image" else "Target source(s)")
    opts.add(g, "--phasecal", nargs="+", metavar="NAME", basic=roles, help="Phase calibrator(s)")
    opts.add(g, "--fringe-finder", nargs="+", dest="fringe_finder", metavar="NAME", basic=roles,
             help="Fringe finder(s)")
    opts.add(g, "--check-source", nargs="+", dest="check_source", metavar="NAME", basic=roles,
             help="Check source(s). Roles not given are those of the previous run, or inferred from the data")
    opts.add(g, "--config", metavar="FILE", basic=command in _CONFIGURED, help="TOML configuration file")
    # Any subcommand may have to import (the pipeline imports when no data is on disk), so the import options
    # are common; the password is never written to .project.json.
    g = "Raw data and archive"
    opts.add(g, "--files", nargs="+", metavar="FILE", basic=data,
             help="FITS-IDI file(s) or a glob pattern; default: those in the working directory, else downloaded")
    opts.add(g, "--obsdate", metavar="YYMMDD", basic=data,
             help="Observing date for the archive download (found on its own when omitted)")
    opts.add(g, "--username", basic=data, help="Archive username, for proprietary data")
    opts.add(g, "--password", basic=data, help="Archive password, for proprietary data (never saved)")
    opts.add(g, "--replace-tsys", action="store_true", default=None, dest="replace_tsys", basic=False,
             help="Use the Tsys/gain curves of the .antab even if the data carry some. The dask-ms backend loads "
                  "them into the measurement set, the CASA backend into the FITS-IDI files (only in the import "
                  "step: add --from-step import_data if the data are already imported)")
    g = "Calibration choices"
    opts.add(g, "--refant", basic=False, metavar="ANT[,ANT]",
             help="Preferred reference antenna(s), comma-separated (default: ranked from the data)")
    opts.add(g, "--backend", basic=False, help="Backend (dummy|casa|aips); default from config (casa)")
    opts.add(g, "--no-ionos", dest="ionos", action="store_false", default=None, basic=False,
             help="Do not solve the dispersive (ionospheric) delay in the fringe fit. By default it is solved "
                  "below 8 GHz ([calibration].ionos_max_ghz)")
    opts.add(g, "--phaseref-strategy", dest="phaseref_strategy", basic=False,
             choices=("auto", "single", "sequential", "interpolate", "time"),
             help="Phase-referencing strategy ([phase_referencing].strategy)")
    opts.add(g, "--inverse-phaseref", action="store_true", default=None, dest="inverse_phaseref", basic=False,
             help="Inverse phase referencing: solve the phases on the targets, transfer them to the calibrators")
    opts.add(g, "--callib", action="store_true", default=None, basic=False,
             help="CASA backend: cal-library files instead of explicit gaintable/gainfield/interp/spwmap/calwt")
    g = "Run"
    if command == "pipeline":
        opts.add(g, "--list-steps", action="store_true",
                 help="List the steps in order, with those already done (with -p), and exit")
        opts.add(g, "--from-step", dest="from_step", metavar="STEP",
                 help="Run again from this step on: it and every step after it are done again")
        opts.add(g, "--to-step", dest="to_step", metavar="STEP",
                 help="Stop once this step is done (a later run goes on from there)")
        opts.add(g, "--scratch", action="store_true",
                 help="Start over: forget what is done and reset the data (calibration and flags) first. Without "
                      "it the run goes on where the last one stopped")
        opts.add(g, "--restore-flags", dest="restore_flags", action="store_true", basic=False,
                 help="Start from the flags the data had when the first step to run (--from-step, else the first "
                      "one not done) ran before, instead of those the previous run left; implied by --scratch")
        opts.add(g, "--force", action="store_true", basic=False, help="The same as --scratch")
    else:
        opts.add(g, "--force", action="store_true", basic=command not in ("summary", "plot", "report", "notebook"),
                 help="Run the steps again even if they are done")
        opts.add(g, "--scratch", action="store_true", basic=False, help="The same as --force")
    opts.add(g, "-v", "--verbose", action="store_true", help="Show the debugging messages as well")


def _describe_option(action: argparse.Action) -> str:
    """Return a compact usage-like description of one option (with its choices)."""
    name = action.option_strings[-1]
    if action.nargs == 0:
        return name
    if action.choices is not None:
        value = "{" + ",".join(str(c) for c in action.choices) + "}"
    else:
        value = action.metavar or action.dest.upper()
    suffix = " ..." if action.nargs in ("+", "*") else ""
    return f"{name} {value}{suffix}"


def _options_listing(parser: argparse.ArgumentParser) -> str:
    """Every option of every subcommand (``vlbipy --help-all``): those of a project once, then each command's own."""
    subparsers = _subparsers(parser)
    shown = lambda action: action.option_strings and not {"--help", "--help-all"} & set(action.option_strings)
    common = [action for action in subparsers["import"]._actions if shown(action)]
    common_flags = {action.option_strings[-1] for action in common}
    lines = ["Options of every command that takes a project (-p):",
             "  " + ", ".join(_describe_option(action) for action in common), "",
             "Options of each command (vlbipy COMMAND --help-all describes them):"]
    for name in COMMANDS:
        parts = []
        actions = subparsers[name]._actions
        project = any("--files" in action.option_strings for action in actions)
        for action in actions:
            if not action.option_strings and action.dest not in ("help", "command"):
                choices = ",".join(str(c) for c in action.choices if c) if action.choices else action.dest
                parts.append(f"[{{{choices}}} ...]")  # positional selector
            elif shown(action) and not (project and action.option_strings[-1] in common_flags):
                parts.append(_describe_option(action))
        lines.append(f"  {name:<10} {', '.join(parts) or '-'}")
    return "\n".join(lines)


def _main_description() -> str:
    """``vlbipy -h``: the commands by group, and examples."""
    lines = ["VLBI data reduction: the whole pipeline in one command, or one stage at a time.", ""]
    for title, commands in COMMAND_GROUPS:
        lines.append(f"{title}:")
        lines += [f"  {name:<10} {text}" for name, text in commands]
        lines.append("")
    return "\n".join(lines) + "\n" + _EXAMPLES


def build_parser(full: bool = False) -> argparse.ArgumentParser:
    """The argument parser: one subparser per command. ``full`` shows every option in the help (``--help-all``);
    otherwise each command's help shows the options most runs need."""
    parser = argparse.ArgumentParser(prog="vlbipy", usage="vlbipy COMMAND [options]", description=_main_description(),
                                     formatter_class=_MainFormatter)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}",
                        help="Show the vlbipy version and exit")
    parser.add_argument("--help-all", action=_HelpAll, help="Show every option of every command")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND", help=argparse.SUPPRESS)
    helps = {name: text for _, commands in COMMAND_GROUPS for name, text in commands}

    def command(name: str, description: str = "", usage: str = "", **kwargs) -> _Options:
        p = sub.add_parser(name, help=helps[name], description=description or helps[name],
                           usage=usage or f"vlbipy {name} -p CODE [options]",
                           formatter_class=_Formatter, **kwargs)
        return _Options(p, name, full)

    opts = command("pipeline", aliases=["run"], usage="vlbipy pipeline -p CODE [options]   (or: vlbipy run ...)",
                   description="The whole reduction: import, flagging, calibration, self-calibration, imaging and "
                               "the report. It goes on where the last run stopped; --list-steps names the steps "
                               "--from-step and --to-step take.")
    _project_options(opts)
    opts.add("Display", "--tui", action="store_true",
             help="Follow the run in a terminal display (closing it can leave the run going: vlbipy monitor)")
    opts.add("Display", "--summary-only", action="store_true", basic=False,
             help="Import and print the summary, then stop (as vlbipy summary)")
    opts.add("Display", "--dashboard", action="store_true", basic=False,
             help="Build the HTML overview and open it in the browser (as vlbipy report --open)")
    opts.finish()

    opts = command("import")
    _project_options(opts)
    opts.finish()

    opts = command("flag", usage="vlbipy flag [STEP ...] -p CODE [options]")
    opts.parser.add_argument("steps", nargs="*", default=[], choices=FLAG_STEPS + [[]], metavar="STEP",
                             help=f"Step(s) to run, in the order given: {', '.join(FLAG_STEPS)}. Default: apriori, "
                                  "quack, initial")
    _project_options(opts)
    g = "Flag files and smart-outliers"
    opts.add(g, "--flagfile", metavar="FILE", help="Apply the flags of a flag command file")
    opts.add(g, "--dry-run", action="store_true", dest="dry_run",
             help="smart-outliers: write the flag commands and the report under flags/, apply nothing")
    opts.add(g, "--field", default="", basic=False, help="smart-outliers: source name(s), comma-separated "
                                                         "(default: every source)")
    opts.add(g, "--column", choices=["data", "corrected"], default="corrected", basic=False,
             help="smart-outliers: data column (raw 'data': phases aligned within each scan)")
    opts.add(g, "--sigma", type=float, basic=False, help="smart-outliers: outlier threshold of a visibility "
                                                         "(default 3)")
    opts.add(g, "--antenna-sigma", type=float, dest="antenna_sigma", basic=False,
             help="smart-outliers: threshold of an antenna's combined statistic (default 5)")
    opts.add(g, "--no-phases", action="store_true", dest="no_phases", basic=False,
             help="smart-outliers: test the amplitudes only, as |V|-|M| (default: the complex values, "
                  "the phases with their own noise)")
    opts.finish()

    opts = command("calibrate", usage="vlbipy calibrate [STEP ...] -p CODE [options]")
    opts.parser.add_argument("steps", nargs="*", default=[], choices=CALIBRATE_STEPS + [[]], metavar="STEP",
                             help=f"Step(s) to run, in the order given: {', '.join(CALIBRATE_STEPS)}. Default: "
                                  "a_priori, instrumental (delays, fringe fit, bandpass, delays again), apply")
    _project_options(opts)
    opts.finish()

    opts = command("selfcal", description="Self-calibrate with difmapy: the fringe finders first, whose amplitude "
                                          "corrections go to every source, then the phase calibrators, whose "
                                          "amplitude and phase corrections go to their targets; every source is "
                                          "split again with the result.")
    _project_options(opts)
    opts.finish()

    opts = command("image", description="Image the sources with difmapy (model fit, all the components restored), "
                                        "at every robust weighting of [imaging].robust. Default: every source the "
                                        "pipeline images; -t names the ones to image.")
    _project_options(opts)
    opts.add("Imaging", "--robust", nargs="+", type=float, metavar="R",
             help="Briggs robust value(s); default [imaging].robust")
    opts.add("Imaging", "--imager", choices=["difmap", "wsclean", "tclean"], basic=False,
             help="Imager; default [imaging].imager (difmap). The dask-ms backend always uses difmap")
    opts.add("Imaging", "--niter", type=int, basic=False, help="Clean iterations; default from config")
    opts.finish()

    opts = command("export", description="UVFITS of the calibrated data of every source, next to its measurement "
                                         "set in calibrated_data/ (split first when there is none).")
    _project_options(opts)
    opts.finish()

    opts = command("summary")
    _project_options(opts)
    opts.finish()

    opts = command("plot", usage="vlbipy plot [KIND ...] (-p CODE | --ms PATH) [options]")
    opts.parser.add_argument("kinds", nargs="*", default=[], choices=PLOT_KINDS + [[]], metavar="KIND",
                             help=f"Plot kind(s): {', '.join(PLOT_KINDS)}. Default: the standard diagnostic set")
    _project_options(opts, project_required=False)
    g = "Any measurement set"
    opts.add(g, "--ms", metavar="PATH", help="Plot a measurement set directly, without a project")
    opts.add(g, "--field", default="", basic=False, help="Field selection (--ms)")
    opts.add(g, "--scans", nargs="+", basic=False, help="Scan numbers, comma- or space-separated (--ms)")
    opts.add(g, "--column", default="corrected", basic=False, help="Data column (--ms)")
    opts.add(g, "--label", default="", basic=False, help="Output file name label (--ms)")
    opts.add(g, "--outdir", basic=False, help="Output directory (--ms)")
    opts.add(g, "--caltable", basic=False, help="Calibration table, for the caltable kind (--ms)")
    opts.finish()

    p = sub.add_parser(
        "applycal", help=helps["applycal"], formatter_class=_Formatter,
        usage="vlbipy applycal MS CALTABLE ... [options]",
        description="Apply calibration tables to a measurement set, in any order on the command line "
                    "(vlbipy applycal MS TABLE... or vlbipy applycal TABLE... MS). On a set that has "
                    "CORRECTED_DATA the tables are applied on top of it (their corrections multiply what is "
                    "there, flags are added and weights scaled); otherwise to DATA, written to CORRECTED_DATA. "
                    "A table solved on another set (a split, a difmapy self-calibration) is matched by antenna "
                    "name, and --gainfield names are those of the table's fields.")
    opts = _Options(p, "applycal", full)
    p.add_argument("paths", nargs="+", metavar="MS|CALTABLE",
                   help="The measurement set and the calibration table(s), in any order")
    g = "Per table (one value is used for every table)"
    opts.add(g, "--gainfield", nargs="+", help="Gain field(s)")
    opts.add(g, "--interp", nargs="+", help="Interpolation mode(s)")
    opts.add(g, "--spwmap", nargs="+", help="Comma-separated SPW mapping(s)")
    opts.add(g, "--calwt", nargs="+", help="true/false: calibrate the weights")
    g = "What is corrected"
    opts.add(g, "--field", default="", help="Comma-separated field selection")
    for selection in ("spw", "scan"):
        opts.add(g, f"--{selection}", default="", basic=False, help=f"Comma-separated {selection} selection")
    for selection in ("intent", "timerange", "antenna", "observation"):
        opts.add(g, f"--{selection}", default="", basic=False,
                 help=f"CASA {selection} selection (CASA applycal: needs --from-data on a set with CORRECTED_DATA)")
    opts.add(g, "--from-data", action="store_true",
             help="Apply to DATA even when CORRECTED_DATA exists (replacing it, as CASA's applycal)")
    opts.add(g, "--parang", action="store_true",
             help="Apply the parallactic-angle correction (off without it, as in CASA; for data that are not "
                  "calibrated yet)")
    g = "CASA"
    opts.add(g, "--callib", metavar="FILE", basic=False, help="Existing CASA calibration-library file (CASA applycal)")
    opts.add(g, "--applymode", basic=False, help="calflagstrict (default), calflag or calonly")
    opts.add(g, "--flagbackup", action=argparse.BooleanOptionalAction, default=None, basic=False,
             help="Back up the flags before applying")
    opts.add("Run", "-v", "--verbose", action="store_true", help="Show the debugging messages as well")
    opts.finish()

    opts = command("report")
    _project_options(opts)
    opts.add("Report", "--open", action="store_true", help="Open the overview in the default browser")
    opts.finish()

    opts = command("notebook")
    _project_options(opts)
    opts.add("Notebook", "--open", action="store_true", help="Launch JupyterLab on the notebook")
    opts.add("Notebook", "--link", action="store_true",
             help="Link the plots by relative path instead of embedding them: a small notebook that has to stay in "
                  "the work directory")
    opts.finish()

    p = sub.add_parser(
        "monitor", help=helps["monitor"], formatter_class=_Formatter,
        usage="vlbipy monitor [WORK_DIR ...] [-p CODE ...]",
        description="Shows the steps of the run as cards (progress, warnings, errors), what the observation is "
                    "(network, band, bit rate, sources, antennas and their subbands, phase centres) and the files "
                    "it produced. It reads the working directory, so it follows a run started anywhere.")
    opts = _Options(p, "monitor", full)
    p.add_argument("work_dirs", nargs="*", metavar="WORK_DIR",
                   help="Working directory of the project (default: ./CODE for -p CODE, else the current one)")
    opts.add("Project", "-p", "--project", nargs="+", default=[], metavar="CODE",
             help="Project code(s): their ./CODE directories")
    opts.finish()

    opts = command("combine")
    _project_options(opts)
    opts.finish()

    opts = command("ai", usage="vlbipy ai [ACTION ...] -p CODE [options]")
    opts.parser.add_argument(
        "actions", nargs="*", choices=AI_ACTIONS + [[]], default=[], metavar="ACTION",
        help="prediagnose (raw data + Tsys, needs only the import and the a-priori flags), tsys (the Tsys plan), "
             "calibrated (residual antenna gains of the corrected data), flag (distribution flags; with --dry-run "
             "only the list), rules (print the rule base), train (fit the model on the shipped + this project's "
             "annotated features), predict (model labels for this project's features). Default: prediagnose")
    _project_options(opts)
    opts.add("AI", "--dry-run", action="store_true", help="ai flag: write the flag list and report, apply nothing")
    opts.add("AI", "--features", nargs="*", default=[], basic=False, help="ai train: extra feature files (JSONL)")
    opts.finish()

    from .agent_skills import AGENT_DIRS
    p = sub.add_parser(
        "skills", help=helps["skills"], formatter_class=_Formatter,
        usage="vlbipy skills [list|show|path|install] [NAME ...] [options]",
        description="vlbipy ships agent skills on VLBI data reduction (reduce-vlbi-data, reduce-vlbi-vlbipy, "
                    "reduce-vlbi-casa, reduce-vlbi-aips). 'list' shows them and whether the agent's copy is current; "
                    "'show NAME' prints a SKILL.md; 'path [NAME]' prints where they are; 'install [NAME ...]' copies "
                    "them (or links them, --link) to the agent's skills directory.")
    opts = _Options(p, "skills", full)
    p.add_argument("action", nargs="?", default="list", choices=SKILLS_ACTIONS, help="Default: list")
    p.add_argument("names", nargs="*", metavar="NAME", help="Skill name(s); default: all")
    g = "Where"
    opts.add(g, "--agent", choices=list(AGENT_DIRS), default="agents",
             help="Whose skills directory: agents (~/.agents/skills, the open standard read by Codex, Devin and "
                  "others; default), devin, claude, cursor, copilot, windsurf")
    opts.add(g, "--project", metavar="DIR",
             help="Install into the project DIR (e.g. DIR/.agents/skills) instead of the home directory")
    opts.add(g, "--link", action="store_true",
             help="Symbolic links into the installed vlbipy instead of copies (follow an editable install)")
    opts.add(g, "--force", action="store_true", help="Replace skills of the same name that vlbipy did not install")
    opts.add(g, "-v", "--verbose", action="store_true", basic=False, help="Show the debugging messages as well")
    opts.finish()
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate direct CASA command combinations and filesystem inputs."""
    if args.command == "plot":
        if bool(args.project) == bool(args.ms):
            parser.error("plot requires exactly one of -p/--project or --ms")
        if args.ms and not Path(args.ms).is_dir():
            parser.error(f"measurement set not found: {args.ms}")
        if args.ms and not args.kinds:
            parser.error("plot --ms requires at least one KIND")
        return
    if args.command != "applycal":
        return
    for path in args.paths:
        if not Path(path).is_dir():
            parser.error(f"not a measurement set or calibration table: {path}")
    ms, caltables = _ms_and_tables(args.paths)
    if not caltables and not args.callib:
        parser.error("applycal requires at least one CALTABLE or --callib FILE")
    if caltables and args.callib:
        parser.error("CALTABLE arguments and --callib are mutually exclusive")
    if args.callib and not Path(args.callib).exists():
        parser.error(f"calibration path not found: {args.callib}")
    for name in ("gainfield", "interp", "spwmap", "calwt"):
        values = getattr(args, name)
        if values and len(values) not in (1, len(caltables)):
            parser.error(f"--{name} accepts one value or exactly {len(caltables)} values")
    for value in args.calwt or []:
        if value.strip().lower() not in ("true", "false"):
            parser.error(f"--calwt values must be true or false, got {value!r}")
    for value in args.spwmap or []:
        try:
            [int(part) for part in value.split(",") if part.strip()]
        except ValueError:
            parser.error(f"--spwmap values must be comma-separated integers, got {value!r}")


def _broadcast(values: Optional[list[str]], count: int, default):
    """Return one parsed CLI value per calibration table."""
    if not values:
        return [default for _ in range(count)]
    return values * count if len(values) == 1 else values


def _parse_bool(value: str) -> bool:
    """Parse a strict command-line boolean value."""
    normalized = value.strip().lower()
    if normalized not in ("true", "false"):
        raise ValueError(f"expected true or false, got {value!r}")
    return normalized == "true"


def _direct_backend(ms: str):
    """Create a CASA backend and register an arbitrary existing measurement set."""
    path = Path(ms).resolve()
    code = path.stem
    backend = get_backend("casa", work_dir=str(path.parent))
    backend.data.adopt_ms(code, str(path))
    return backend, code


def _build_obs(args: argparse.Namespace) -> VLBIObs:
    """Construct a VLBIObs from the parsed common arguments (plus [import] overrides if given)."""
    refant = [a.strip() for a in args.refant.split(",")] if args.refant else None
    import_cfg = {key: getattr(args, key) for key in ("obsdate", "username", "password", "replace_tsys")
                  if getattr(args, key, None)}
    if getattr(args, "files", None):
        # A single argument may be a glob pattern; the import namespace expands it.
        import_cfg["files"] = args.files[0] if len(args.files) == 1 else list(args.files)
    overrides = {"import": import_cfg} if import_cfg else {}
    if args.ionos is False:
        # --no-ionos: never solve the dispersive delay, whatever the frequency.
        overrides.setdefault("calibration", {})["ionos"] = False
    if args.callib:
        # --callib opts into the CASA cal-library path; absent leaves config/default.
        overrides.setdefault("calibration", {})["callib"] = True
    # `vlbipy image -t NAME` names the sources to image: the roles stay those of the previous run.
    target = None if args.command == "image" else args.target
    return VLBIObs(args.project, network=args.network, backend=args.backend, target=target,
                   phasecal=args.phasecal, fringe_finder=args.fringe_finder,
                   check_source=getattr(args, "check_source", None), refant=refant,
                   phaseref_strategy=getattr(args, "phaseref_strategy", None),
                   inverse_phaseref=getattr(args, "inverse_phaseref", None),
                   config=args.config, **overrides)


def format_steps(statuses: Optional[dict] = None) -> str:
    """Return the pipeline steps as a numbered text listing, in execution order.

    Every listed step is a valid ``--from-step`` value. ``statuses`` (step name -> recorded
    status, e.g. from :meth:`vlbipy.state.StepState.status`) adds a status column; steps
    without a record show ``-``.
    """
    from .observation import STEP_ORDER
    width = max(len(step) for step in STEP_ORDER)
    lines = []
    for number, step in enumerate(STEP_ORDER, start=1):
        line = f"{number:3d}  {step:<{width}}"
        if statuses is not None:
            line += f"  {statuses.get(step) or '-'}"
        lines.append(line.rstrip())
    return "\n".join(lines)


def _cmd_list_steps(obs: Optional[VLBIObs]) -> int:
    """Print the pipeline steps (per project with their recorded status when ``obs`` is given)."""
    note = ("--from-step STEP runs that step and every step after it again; --to-step STEP stops once it is done. "
            "Per-source steps (selfcal_*, clean_*) run after all of these.")
    if obs is None:
        print(f"Pipeline steps, in order:\n{format_steps()}\n{note}")
        return 0
    from .observation import STEP_ORDER
    for observation in obs.observations:
        statuses = {step: observation.state.status(step) for step in STEP_ORDER}
        print(f"Pipeline steps of {observation.project_code}, in order (status from the last run):\n"
              f"{format_steps(statuses)}")
    print(note)
    return 0


def _cmd_pipeline(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Full pipeline (or --summary-only / --dashboard / --list-steps)."""
    if args.list_steps:
        return _cmd_list_steps(obs)
    if args.dashboard:
        from .dashboard import serve_dashboard
        obs.import_data(force=False)
        for observation in obs.observations:
            observation.flag.statistics()
        serve_dashboard(obs)
        return 0
    if args.summary_only:
        obs.import_data(force=args.force)
        print(obs.summary())
        return 0
    obs.run(force=args.scratch, scratch=args.scratch, from_step=args.from_step or "", to_step=args.to_step or "",
            restore_flags=bool(args.restore_flags or args.scratch))
    return 0


def _cmd_import(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Import: download the raw data if missing, import to MS if missing, print the summary."""
    obs.import_data(force=args.force)
    print(obs.summary())
    return 0


def _run_step(namespace, step: str, force: bool):
    """``namespace.<step>(force=...)``; ``force`` only for the steps that take it."""
    method = getattr(namespace, step.replace("-", "_"))
    logger.info("running step {}", step)
    return method(force=force) if "force" in inspect.signature(method).parameters else method()


def _cmd_calibrate(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Calibration: the first pass (``obs.calibrate()``), or the steps given."""
    obs.import_data(force=False)
    if args.steps:
        for step in args.steps:
            _run_step(obs.calibrate, step, args.force)
    else:
        obs.calibrate(force=args.force)
    return 0


def _cmd_flag(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Flagging: the default chain, only the steps given via --steps, and/or a flag file."""
    obs.import_data(force=False)
    if args.flagfile:
        logger.info("flag: applying flag file {}", args.flagfile)
        obs.flag.from_file(args.flagfile, force=args.force)
    if args.steps:
        for step in args.steps:
            if step == "smart-outliers":
                overrides = {k: v for k, v in (("sigma", args.sigma), ("antenna_sigma", args.antenna_sigma)) if v}
                if args.no_phases:
                    overrides["use_phases"] = False
                obs.flag.smart_outliers(args.field or None, stage="manual", column=args.column, dry_run=args.dry_run,
                                        force=True, **overrides)
                continue
            _run_step(obs.flag, step, args.force)
    elif not args.flagfile:
        obs.flag(force=args.force)
    return 0


def _cmd_selfcal(obs: VLBIObs, args: argparse.Namespace) -> int:
    """The self-calibration stage (``obs.selfcal.run_all``)."""
    obs.import_data(force=False)
    results = obs.selfcal.run_all(force=args.force)
    for result in (results if isinstance(results, list) else [results]):
        for source, outcome in result.items():
            print(f"{source}: {outcome}")
    return 0


def _cmd_image(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Imaging: the sources given with -t, else every source the pipeline images."""
    obs.import_data(force=False)
    robust = args.robust if args.robust else obs.config.get("imaging", {}).get("robust", [0])
    targets = args.target or obs.imaging_sources()
    kwargs = {}
    if args.imager:
        kwargs["imager"] = args.imager
    if args.niter is not None:
        kwargs["niter"] = args.niter
    for tgt in targets:
        logger.info("image: cleaning {} (robust={})", tgt, robust)
        obs.clean(target=tgt, robust=robust, **kwargs)
    return 0


def _table_kind(path: str) -> str:
    """``"ms"``, ``"caltable"`` or ``""`` from the type line of a CASA table's ``table.info``."""
    info = Path(path) / "table.info"
    try:
        first = info.read_text(errors="replace").splitlines()[0].lower()
    except (OSError, IndexError):
        return ""
    if "measurement set" in first:
        return "ms"
    return "caltable" if "calibration" in first else ""


def _ms_and_tables(paths: list[str]) -> tuple[str, list[str]]:
    """The measurement set and the calibration tables of the positional arguments, given in any order.

    A calibration table says so in its ``table.info``; the measurement set is the one path that is not one
    (not every writer labels a measurement set as such).
    """
    kinds = [_table_kind(path) for path in paths]
    sets = [path for path, kind in zip(paths, kinds) if kind == "ms"] or \
        [path for path, kind in zip(paths, kinds) if kind != "caltable"]
    if len(sets) != 1:
        if not any(kinds):                        # nothing recognised: the documented order
            return paths[0], list(paths[1:])
        raise SystemExit(f"applycal: expected one measurement set among {', '.join(paths)} "
                         f"(found {len(sets)})")
    return sets[0], [path for path in paths if path != sets[0]]


def _cmd_applycal(obs: Optional[VLBIObs], args: argparse.Namespace) -> int:
    """Apply calibration tables (natively, on top of CORRECTED_DATA when there is one) or a CASA cal-library."""
    ms, caltables = _ms_and_tables(args.paths)
    ms = str(Path(ms).resolve())
    casa_selection = {name: getattr(args, name) for name in ("intent", "timerange", "antenna", "observation")
                      if getattr(args, name)}
    if args.callib or casa_selection:
        has_corrected = (Path(ms) / "table.dat").exists() and _has_corrected(ms)
        if has_corrected and not args.from_data:
            raise SystemExit("applycal: --callib and the --intent/--timerange/--antenna/--observation selections "
                             "go through CASA's applycal, which replaces CORRECTED_DATA from DATA: add --from-data")
        backend, code = _direct_backend(ms)
        task_kwargs = {name: getattr(args, name) for name in
                       ("spw", "intent", "timerange", "antenna", "scan", "observation", "applymode", "flagbackup")
                       if getattr(args, name) not in (None, "")}
        parang = bool(args.parang)
        if args.callib:
            backend.calibrate.apply_callib(code, str(Path(args.callib).resolve()), field=args.field,
                                           parang=parang, **task_kwargs)
            return 0
        count = len(caltables)
        gainfields = _broadcast(args.gainfield, count, "")
        interps = _broadcast(args.interp, count, "linear")
        spwmaps = _broadcast(args.spwmap, count, "")
        calwts = _broadcast(args.calwt, count, "true")
        tables = [CalTable(Path(path).suffix.lstrip(".") or Path(path).name, path=str(Path(path).resolve()),
                           gainfield=gainfields[index], interp=interps[index],
                           spwmap=[int(value) for value in spwmaps[index].split(",") if value.strip()],
                           calwt=_parse_bool(calwts[index]))
                  for index, path in enumerate(caltables)]
        backend.calibrate.apply(code, args.field, tables, parang=parang, **task_kwargs)
        return 0
    if not caltables:
        raise SystemExit("applycal: no calibration table given")
    from .solvers.applycal import applycal
    if args.flagbackup:
        from .solvers.flagmanager import flagmanager
        flagmanager(vis=ms, mode="save", versionname="before_applycal", merge="replace")
    count = len(caltables)
    try:
        applycal(ms, [str(Path(path).resolve()) for path in caltables], field=args.field, spw=args.spw,
                 scan=args.scan, gainfield=_broadcast(args.gainfield, count, ""),
                 interp=_broadcast(args.interp, count, "linear"), spwmap=_broadcast(args.spwmap, count, ""),
                 calwt=_broadcast(args.calwt, count, "true"), parang=args.parang,
                 applymode=args.applymode or "calflagstrict", on_corrected=False if args.from_data else None)
    except (ValueError, NotImplementedError) as exc:
        raise SystemExit(f"applycal: {exc}") from exc
    return 0


def _has_corrected(ms: str) -> bool:
    """Whether a measurement set (or Multi-MS) has a CORRECTED_DATA column."""
    from .solvers.msio import ms_parts, open_table
    handle = open_table(ms_parts(ms)[0])
    try:
        return "CORRECTED_DATA" in handle.colnames()
    finally:
        handle.close()


def _parse_scans(values: Optional[list[str]]) -> Optional[list[int]]:
    """Parse comma- and whitespace-separated scan numbers."""
    return ([int(scan) for value in values for scan in value.split(",") if scan] if values else None)


def _cmd_direct_plot(args: argparse.Namespace) -> int:
    """Dispatch plot kinds directly to CASA plot operations for an arbitrary MS."""
    backend, code = _direct_backend(args.ms)
    common = {"field": args.field, "scans": _parse_scans(args.scans), "refant": args.refant or "",
              "column": args.column, "label": args.label}
    if args.outdir:
        common["outdir"] = str(Path(args.outdir).resolve())
    methods = {"spectrum": "spectrum", "autocorr": "autocorr", "radplot": "radplot",
               "lightcurve": "lightcurve", "timeseries": "timeseries", "subband_phases": "subband_phases",
               "baseline_corner": "baseline_corner", "corners": "baseline_corners", "scan_snr": "scan_snr"}
    results = []
    for kind in args.kinds:
        if kind in ("uv_coverage", "diagnostic"):
            results.append(backend.plot.diagnostic(code, "uv_coverage", **common))
        elif kind in ("caltable", "caltables"):
            if not args.caltable:
                raise ValueError(f"direct {kind} plotting requires --caltable PATH")
            results.append(backend.plot.caltable(code, args.caltable))
        elif kind in methods:
            kwargs = dict(common)
            if kind == "lightcurve":
                kwargs["fields"] = [args.field] if args.field else None
            elif kind == "subband_phases":
                kwargs["fields"] = [args.field] if args.field else []
            results.append(getattr(backend.plot, methods[kind])(code, **kwargs))
        else:
            raise ValueError(f"plot kind {kind!r} has no direct-MS implementation")
    for result in results:
        for path in (result if isinstance(result, list) else [result]):
            print(path)
    return 0


def _cmd_plot(obs: Optional[VLBIObs], args: argparse.Namespace) -> int:
    """Plot through VLBIObs, or dispatch directly when --ms is supplied."""
    if args.ms:
        return _cmd_direct_plot(args)
    obs.import_data(force=False)
    kinds_results = ([getattr(obs.plot, kind)() for kind in args.kinds] if args.kinds
                     else [obs.plot()])
    for result in kinds_results:
        for path in (result if isinstance(result, list) else [result]):
            print(path)
    return 0


def _cmd_summary(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Import the data and print the observation summary."""
    obs.import_data(force=args.force)
    print(obs.summary())
    return 0


def _cmd_export(obs: VLBIObs, args: argparse.Namespace) -> int:
    """UVFITS of the calibrated data of every source."""
    obs.import_data(force=False)  # ensure the data is imported first
    for observation in obs.observations:
        for path in observation.export().values():
            print(path)
    return 0


def _cmd_combine(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Multi-epoch stage on already-calibrated epochs."""
    obs.import_data(force=False)
    obs.combine(force=args.force)
    return 0


def _cmd_notebook(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Write the reduction notebook(s), plots embedded unless ``--link``; optionally open JupyterLab on the first."""
    try:
        obs.import_data(force=False)
    except Exception as exc:  # noqa: BLE001 - cached metadata is enough for the notebook
        logger.warning("notebook: could not reload the data ({}); using the cached metadata", exc)
    paths = [p for p in obs.notebook(embed=not args.link) if p]
    for path in paths:
        print(path)
    if args.open and paths:
        import subprocess
        subprocess.Popen([sys.executable, "-m", "jupyterlab", paths[0]])
    return 0 if paths else 1


def _cmd_report(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Build the static HTML dashboard from the products already on disk."""
    from .dashboard import build_dashboard, serve_dashboard
    try:
        obs.import_data(force=False)
    except Exception as exc:  # noqa: BLE001 - a reportable project may have lost its MS
        logger.warning("report: could not reload the data ({}); using the cached metadata", exc)
    for observation in obs.observations:
        try:
            observation.flag.statistics()
        except Exception:  # noqa: BLE001 - without the MS there are no flags to count
            logger.debug("report: flag statistics unavailable for {}", observation.project_code)
    # Every project of a campaign has its own dashboard and summary.md (build_dashboard reads one observation).
    for observation in obs.observations:
        index = serve_dashboard(observation) if args.open else build_dashboard(observation)
        print(index)
    campaign = obs.campaign_report() if len(obs.observations) > 1 else None
    if campaign is not None:
        print(campaign)
    return 0


def _model_summary(stage: str, info: dict) -> str:
    """One line per trained forest: rows, balanced accuracy of both validations, classes."""
    def fmt(scores):
        return "-" if scores.get("balanced") is None else f"{scores['accuracy']:.0%} (balanced {scores['balanced']:.0%})"
    return (f"{stage:14s} {info['rows']:5d} rows; 5-fold {fmt(info['kfold'])}; leave-one-experiment-out "
            f"{fmt(info['loeo'])}; classes {info['classes']}")


def _cmd_ai(obs: VLBIObs, args: argparse.Namespace) -> int:
    """AI-mode actions on one project (see :mod:`vlbipy.ai`)."""
    from .ai import knowledge, model
    from .ai.features import read_rows
    actions = list(getattr(args, "actions", None) or ["prediagnose"])
    if "rules" in actions:
        print(knowledge.describe())
        actions.remove("rules")
    if not actions:
        return 0
    if obs is None:                      # train on the shipped sets (and --features) only
        summary = model.train(model.training_files([p for p in args.features if Path(p).is_file()]))
        for stage, info in summary.items():
            print(_model_summary(stage, info))
        return 0
    for observation in obs.observations:
        ai = observation.ai
        if any(a in actions for a in ("prediagnose", "tsys", "calibrated", "flag")):
            obs.import_data(force=False)
        if "prediagnose" in actions or "tsys" in actions:
            report = ai.prediagnose(force=args.force or "tsys" in actions)
            for key, decision in report.get("tsys", {}).get("decisions", {}).items():
                if decision["action"] != "keep" or decision.get("exponent") or decision["window"] != 600.0:
                    print(f"tsys {key:10s} {decision['action']:10s} window {decision['window']:6.0f} s  "
                          f"{decision['reason']}")
        if "calibrated" in actions:
            ai.postdiagnose()
        if "flag" in actions:
            report = ai.flag_distribution(force=True, apply=not args.dry_run)
            print(f"{report.get('commands', 0)} flag command(s) ({report.get('outlier_bins', 0)} outlier bins); "
                  f"list in {ai.dir}")
        if "train" in actions:
            extra = list(args.features) + [str(ai.dir / f"{observation.project_code}.features.jsonl")]
            summary = model.train(model.training_files([p for p in extra if Path(p).is_file()]))
            for stage, info in summary.items():
                print(_model_summary(stage, info))
        if "predict" in actions:
            path = ai.dir / f"{observation.project_code}.features.jsonl"
            rows = model.predict_rows(read_rows(path)) if path.is_file() else []
            for row in rows:
                if row.get("model_label", "ok") not in ("ok", "healthy") or row.get("label") not in ("ok", "healthy"):
                    print(f"{row['stage']:14s} {row['unit']:24s} rules={row['label']:30s} "
                          f"model={row.get('model_label', '-')} ({row.get('model_p', 0):.2f})")
    return 0


def _cmd_skills(args: argparse.Namespace) -> int:
    """List, show, locate or install the shipped agent skills (no project needed)."""
    from . import agent_skills
    if args.action == "show":
        for name in args.names or [s.name for s in agent_skills.available()]:
            print((agent_skills.get(name).path / "SKILL.md").read_text(encoding="utf-8"))
        return 0
    if args.action == "path":
        paths = [agent_skills.get(name).path for name in args.names] if args.names else [agent_skills.SKILLS_DIR]
        print("\n".join(str(p) for p in paths))
        return 0
    if args.action == "install":
        for path in agent_skills.install(args.names or None, agent=args.agent, project=args.project, link=args.link,
                                         force=args.force):
            print(path)
        return 0
    base = agent_skills.target_dir(args.agent, args.project)
    print(f"Skills shipped with vlbipy (state in {base}):")
    for skill, state in agent_skills.status(args.agent, args.project):
        print(f"  {skill.name:20s} {state:16s} {skill.description[:90]}")
    print("Install or update with: vlbipy skills install [--agent AGENT] [--project DIR] [--link]")
    return 0


#: Dispatch table mapping subcommand name -> handler(obs, args) -> exit code.
#: "run" stays as a hidden alias of "pipeline".
_HANDLERS = {"pipeline": _cmd_pipeline, "run": _cmd_pipeline, "import": _cmd_import,
             "calibrate": _cmd_calibrate, "flag": _cmd_flag, "selfcal": _cmd_selfcal,
             "image": _cmd_image, "plot": _cmd_plot, "applycal": _cmd_applycal,
             "summary": _cmd_summary, "export": _cmd_export, "report": _cmd_report,
             "notebook": _cmd_notebook, "combine": _cmd_combine, "ai": _cmd_ai}


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point.

    Parameters
    ----------
    argv : list of str, optional
        Argument vector (defaults to ``sys.argv[1:]``).

    Returns
    -------
    int
        Process exit code (0 = success).
    """
    from_command_line = argv is None
    argv = list(sys.argv[1:] if argv is None else argv)
    original_argv = list(argv)
    if not argv:
        build_parser().print_help()
        return 0
    # Default form: `vlbipy -p CODE ...` (no subcommand) is treated as `vlbipy pipeline ...`.
    if argv[0].startswith("-") and argv[0] not in ("-h", "--help", "--help-all", "--version"):
        argv.insert(0, "pipeline")

    # `--list-steps` needs no project: without one, print the plain list before -p is required.
    if "--list-steps" in argv and argv[0] in ("pipeline", "run") and not {"-p", "--project"} & set(argv):
        return _cmd_list_steps(None)

    parser = build_parser()
    args = _relocate_selectors(parser.parse_args(argv))
    # One flag of two names: --scratch for the pipeline (start over), --force for a step (run it again).
    args.force = args.scratch = getattr(args, "force", False) or getattr(args, "scratch", False)
    _validate_args(parser, args)
    configure_logging("DEBUG" if getattr(args, "verbose", False) else "INFO")
    capture_python_warnings()                  # library warnings go to the run log, not the terminal

    if args.command == "monitor":
        return _cmd_monitor(args)
    if args.command in ("pipeline", "run") and getattr(args, "tui", False):
        from .tui import run_pipeline
        return run_pipeline([a for a in original_argv if a != "--tui"])
    if args.command == "skills":
        try:
            return _cmd_skills(args)
        except (KeyError, ValueError, FileExistsError) as exc:
            logger.error("skills failed: {}", exc)
            return 1
    if args.command == "ai" and args.actions and set(args.actions) <= {"rules", "train"}:
        return _cmd_ai(None, args)       # the rule base and the shipped training sets need no project
    # The work starts here: under a memory limit of its own where systemd gives one (vlbipy.memory_scope).
    from .memory_ledger import install_cleanup
    from .memory_scope import run_in_scope
    if from_command_line:                     # not for a main() called with its arguments (tests, scripts)
        run_in_scope(original_argv)
    install_cleanup()
    obs = None if args.command == "applycal" or (args.command == "plot" and args.ms) else _build_obs(args)
    followed = (args.command in ("pipeline", "run") and obs is not None
                and not (args.list_steps or args.dashboard or args.summary_only))
    if followed:                              # for `vlbipy monitor` and `--tui` (vlbipy.live)
        live.start_run([(o.project_code, o.work_dir) for o in obs.observations], original_argv)
    exit_code = 1
    try:
        exit_code = _HANDLERS[args.command](obs, args)
    except KeyboardInterrupt:
        exit_code = 130
        raise
    except Exception as exc:  # noqa: BLE001 - top-level CLI guard
        logger.error("{} failed: {}", args.command, exc)
        exit_code = 1
    finally:
        if followed:
            live.stop_run(exit_code)
    return exit_code


def _cmd_monitor(args: argparse.Namespace) -> int:
    """``vlbipy monitor``: the terminal display of a run (:mod:`vlbipy.tui`)."""
    dirs = [Path(d) for d in args.work_dirs] + [Path(code) for code in args.project]
    if not dirs:
        dirs = [Path(".")]
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:
        logger.error("monitor: not a directory: {}", ", ".join(missing))
        return 1
    from .tui import monitor
    return monitor(dirs)


if __name__ == "__main__":
    sys.exit(main())
