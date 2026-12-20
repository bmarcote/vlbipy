"""Command-line interface for vlbipy (thin wrapper over :class:`VLBIObs`).

The CLI exposes one subcommand per pipeline stage, each a thin translation of
flags into :class:`~vlbipy.vlbiobs.VLBIObs` namespace calls::

    vlbipy pipeline -p RSM07 --network EVN --target 3C286  # full default pipeline
    vlbipy pipeline -p EG078B --username EG078B --password ...  # proprietary data (any subcommand)
    vlbipy pipeline -p EG078B --obsdate 231015                     # archive date (any subcommand)
    vlbipy import -p RSM07 --obsdate 250916                # download (if needed) + import to MS
    vlbipy export -p RSM07 --format dask-ms                # export MS to dask-ms (lazy/distributed)
    vlbipy calibrate bandpass fringefit -p RSM07           # selected cal steps (positional)
    vlbipy flag aoflagger -p RSM07                         # selected flag steps (positional)
    vlbipy flag smart-outliers -p RSM07 --field J1848+3219 --column corrected --dry-run  # antenna-based outliers
    vlbipy image -p RSM07 --target 3C286 --robust 0 2      # imaging
    vlbipy plot caltables uv_coverage -p RSM07             # diagnostic plots (positional kinds)
    vlbipy summary -p RSM07                                # import + summary

``vlbipy -p RSM07 ...`` (no subcommand) behaves as ``vlbipy pipeline ...``;
``run`` is kept as a hidden alias of ``pipeline``.
"""
from __future__ import annotations

import argparse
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

#: Calibration sub-steps selectable via ``vlbipy calibrate --steps`` (pipeline order).
CALIBRATE_STEPS: list[str] = ["a_priori", "initial_calibration", "bandpass", "fringefit", "apply"]

#: Flagging sub-steps selectable via ``vlbipy flag --steps`` (pipeline order).
FLAG_STEPS: list[str] = ["autocorr", "edges", "quack", "tfcrop", "aoflagger", "smart-outliers"]

#: Plot kinds selectable via ``vlbipy plot --kinds``.
PLOT_KINDS: list[str] = ["caltables", "caltable", "tplot", "uv_coverage", "diagnostic", "elevation",
                         "amp_vs_time", "phase_vs_time", "autocorr", "crosscorr", "scan_snr",
                         "scan_diagnostics", "spectrum", "radplot", "timeseries", "corners",
                         "baseline_corner", "subband_phases", "lightcurve", "final_data"]

#: Known subcommand names (used to route the no-subcommand form to ``pipeline``).
COMMANDS: list[str] = ["pipeline", "import", "calibrate", "flag", "image", "plot", "applycal", "summary", "export",
                       "report", "ai", "skills", "monitor"]

#: Actions of ``vlbipy skills`` (positional; the first is the default).
SKILLS_ACTIONS: list[str] = ["list", "show", "path", "install"]

#: AI-mode actions selectable via ``vlbipy ai`` (positional).
AI_ACTIONS: list[str] = ["prediagnose", "tsys", "calibrated", "flag", "rules", "train", "predict"]

#: Positional selector per subcommand: attribute name and its valid values.
_SELECTORS: dict[str, tuple[str, list[str]]] = {"calibrate": ("steps", CALIBRATE_STEPS),
                                               "flag": ("steps", FLAG_STEPS),
                                               "plot": ("kinds", PLOT_KINDS),
                                               "ai": ("actions", AI_ACTIONS)}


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


def _common_parser(*, project_required: bool = True) -> argparse.ArgumentParser:
    """Return a parent parser with the options shared by pipeline subcommands."""
    p = argparse.ArgumentParser(add_help=False, formatter_class=RichHelpFormatter)
    p.add_argument("-p", "--project", nargs="+", required=project_required, help="Project code(s)")
    p.add_argument("-n", "--network", help="VLBI network (e.g. EVN, VLBA, LBA, or a plugin name)")
    p.add_argument("--backend", help="Backend (dummy|casa|aips); default from config (casa)")
    p.add_argument("-t", "--target", nargs="+", help="Target source name(s)")
    p.add_argument("--phasecal", nargs="+", help="Phase calibrator name(s)")
    p.add_argument("--fringe-finder", nargs="+", dest="fringe_finder", help="Fringe finder name(s)")
    p.add_argument("--check-source", nargs="+", dest="check_source", help="Check source name(s)")
    p.add_argument("--refant", help="Preferred reference antenna(s), comma-separated")
    p.add_argument("--config", help="Path to a TOML config file")
    p.add_argument("--force", action="store_true", help=argparse.SUPPRESS)  # alias of --scratch (merged)
    p.add_argument("--no-ionos", dest="ionos", action="store_false", default=None,
                   help="Do not solve the dispersive (ionospheric) delay in the fringe fit. "
                        "By default it is solved below 8 GHz ([calibration].ionos_max_ghz), where the "
                        "ionosphere matters.")
    p.add_argument("--phaseref-strategy", dest="phaseref_strategy",
                   choices=("auto", "single", "sequential", "interpolate", "time"),
                   help="Phase-referencing strategy of [phase_referencing].strategy")
    p.add_argument("--inverse-phaseref", action="store_true", default=None, dest="inverse_phaseref",
                   help="Inverse phase referencing: solve the phases on the targets, "
                        "transfer them to the calibrators")
    p.add_argument("--callib", action="store_true", default=None,
                   help="Use CASA cal-library files instead of explicit parallel "
                        "gaintable/gainfield/interp/spwmap/calwt parameters.")
    p.add_argument("--scratch", action="store_true",
                   help="Start over: forget all recorded progress, reset the data "
                        "(clearcal + unflag) and re-run the steps. Without it the run "
                        "resumes where it stopped.")
    p.add_argument("--from-step", dest="from_step", metavar="STEP",
                   help="Re-run from this step onward, invalidating it and everything after")
    p.add_argument("--restore-flags", dest="restore_flags", action="store_true",
                   help="Start from the flags the data had when the first step to run (--from-step, else the "
                        "first one not done yet) ran before, instead of the flags the previous run left; "
                        "implied by --scratch (as-imported flags)")
    # Any subcommand may have to download (the pipeline imports when no data is on disk), so the
    # archive options are common; the password is never written to .project.json.
    p.add_argument("--obsdate", help="Observing date (YYMMDD) for the archive download; "
                                     "auto-resolved from the data or the EVN archive if omitted")
    p.add_argument("--username", help="Archive username for proprietary data")
    p.add_argument("--password", help="Archive password for proprietary data")
    # Likewise the import options: whichever subcommand ends up importing the data uses them.
    p.add_argument("--files", nargs="+", metavar="FILE",
                   help="Explicit FITS-IDI file(s) or a glob pattern; skips search/download")
    p.add_argument("--replace-tsys", action="store_true", default=None, dest="replace_tsys",
                   help="Use the Tsys/gain curves of the .antab even if the data already carry some. The dask-ms "
                        "backend loads them into the measurement set, the CASA backend into the FITS-IDI files "
                        "(only takes effect in the import step: add --force, --scratch or --from-step import_data "
                        "if the data are already imported)")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose (DEBUG) logging")
    return p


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


def _options_epilog(sub: argparse._SubParsersAction, common: argparse.ArgumentParser) -> str:
    """Build an epilog listing, per subcommand, its specific options (introspected).

    Also lists the common options once, so the main --help shows everything each
    subcommand accepts without having to run '<subcommand> --help'.
    """
    common_flags = {s for action in common._actions for s in action.option_strings}
    lines = ["Options per subcommand (each also accepts the common options below):"]
    described: set[int] = set()
    for name, subparser in sub.choices.items():
        if name not in COMMANDS or id(subparser) in described:
            continue  # skip hidden aliases (e.g. 'run') and duplicates
        described.add(id(subparser))
        parts = []
        for action in subparser._actions:
            if not action.option_strings and action.dest not in ("help", "command"):
                choices = ",".join(str(c) for c in action.choices if c) if action.choices else action.dest
                parts.append(f"[{{{choices}}} ...]")  # positional selector
            elif action.option_strings and "--help" not in action.option_strings \
                    and action.option_strings[-1] not in common_flags:
                parts.append(_describe_option(action))
        detail = ", ".join(parts) or "(common options only)"
        lines.append(f"  {name:<10} {detail}")
    lines.append("")
    lines.append("Common options (all subcommands):")
    common_detail = ", ".join(_describe_option(action) for action in common._actions
                              if action.option_strings)
    lines.append(f"  {common_detail}")
    lines.append("")
    lines.append("For more information, visit: https://vlbipy.readthedocs.io/")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with one subparser per pipeline stage."""
    common = _common_parser()
    direct_plot_common = _common_parser(project_required=False)
    parser = argparse.ArgumentParser(
        prog="vlbipy",
        description="Backend-agnostic VLBI data reduction suite (API-first).",
        formatter_class=RawDescriptionRichHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}",
                        help="Show the vlbipy version (from pyproject.toml) and exit")
    sub = parser.add_subparsers(dest="command", required=True, metavar="{" + ",".join(COMMANDS) + "}")

    p_pipe = sub.add_parser(
        "pipeline", parents=[common], formatter_class=RichHelpFormatter, aliases=["run"],
        help="Run the full default pipeline end to end (the default subcommand)"
    )
    p_pipe.add_argument("--summary-only", action="store_true", help="Import and print the summary, then stop")
    p_pipe.add_argument("--dashboard", action="store_true", help="Build the HTML dashboard and open it in the browser")
    p_pipe.add_argument("--tui", action="store_true",
                        help="Follow the run in a terminal display: the steps as cards with their progress, what the "
                             "observation is, and at the end the files produced. Closing it can leave the run going "
                             "(`vlbipy monitor` follows it again)")
    p_pipe.add_argument("--list-steps", action="store_true",
                        help="List the pipeline steps in order (all valid for --from-step) and exit; "
                             "with -p it also shows which ones are already done")

    sub.add_parser(
        "import", parents=[common], formatter_class=RichHelpFormatter,
        help="Download the raw data (if not on disk) and import it into a measurement set"
    )

    p_cal = sub.add_parser(
        "calibrate", parents=[common], formatter_class=RichHelpFormatter,
        help="Run calibration (all steps or a selection)"
    )
    p_cal.add_argument("steps", nargs="*", default=[], choices=CALIBRATE_STEPS + [[]], metavar="STEP",
                       help=f"Calibration step(s) to run, in order given. Choices: {', '.join(CALIBRATE_STEPS)}. "
                            "Default: the full calibration chain")

    p_flag = sub.add_parser(
        "flag", parents=[common], formatter_class=RichHelpFormatter,
        help="Run flagging (all steps or a selection)"
    )
    p_flag.add_argument("steps", nargs="*", default=[], choices=FLAG_STEPS + [[]], metavar="STEP",
                        help=f"Flag step(s) to run, in order given. Choices: {', '.join(FLAG_STEPS)}. "
                             "Default: the default flag chain (autocorr, edges, quack, aoflagger)")
    p_flag.add_argument("--flagfile", help="Apply flags from an external flag command file")
    p_flag.add_argument("--field", default="", help="smart-outliers: field name(s), comma-separated (default: every "
                                                    "source)")
    p_flag.add_argument("--column", choices=["data", "corrected"], default="corrected",
                        help="smart-outliers: data column (raw 'data': phases aligned, amplitudes tested only)")
    p_flag.add_argument("--sigma", type=float, help="smart-outliers: outlier threshold of a visibility (default 3)")
    p_flag.add_argument("--antenna-sigma", type=float, dest="antenna_sigma",
                        help="smart-outliers: threshold of an antenna's combined statistic (default 5)")
    p_flag.add_argument("--no-phases", action="store_true", dest="no_phases",
                        help="smart-outliers: test the amplitudes only (phases not calibrated on the source itself)")
    p_flag.add_argument("--dry-run", action="store_true", dest="dry_run",
                        help="smart-outliers: write the flag commands and report under flags/, apply nothing")

    p_img = sub.add_parser(
        "image", parents=[common], formatter_class=RichHelpFormatter,
        help="Image target source(s)"
    )
    p_img.add_argument("--robust", nargs="+", type=float, help="Briggs robust value(s); default from config")
    p_img.add_argument("--imager", choices=["difmap", "wsclean", "tclean"],
                       help="Imager to use; default [imaging].imager (difmap). The dask-ms backend always "
                            "uses difmap")
    p_img.add_argument("--niter", type=int, help="Clean iterations; default from config")

    p_plot = sub.add_parser(
        "plot", parents=[direct_plot_common], formatter_class=RichHelpFormatter,
        help="Produce diagnostic plots"
    )
    p_plot.add_argument("kinds", nargs="*", default=[], choices=PLOT_KINDS + [[]], metavar="KIND",
                        help=f"Plot kind(s) to produce. Choices: {', '.join(PLOT_KINDS)}. "
                             "Default: the standard diagnostic set")
    p_plot.add_argument("--ms", metavar="PATH", help="Plot directly from an existing CASA measurement set")
    p_plot.add_argument("--field", default="", help="CASA field selection for direct-MS plots")
    p_plot.add_argument("--scans", nargs="+", help="Scan numbers (comma- or space-separated)")
    p_plot.add_argument("--column", default="corrected", help="Measurement-set data column")
    p_plot.add_argument("--label", default="", help="Output filename label")
    p_plot.add_argument("--outdir", help="Output directory passed to direct plot operations")
    p_plot.add_argument("--caltable", help="Calibration table path for the direct caltable plot kind")

    p_apply = sub.add_parser(
        "applycal", formatter_class=RichHelpFormatter,
        help="Apply calibration table(s) to any measurement set",
        description="Apply calibration tables to a measurement set, in any order on the command line "
                    "(vlbipy applycal MS TABLE... or vlbipy applycal TABLE... MS). On a set that has "
                    "CORRECTED_DATA the tables are applied on top of it (their corrections multiply what is "
                    "there, flags are added and weights scaled); otherwise to DATA, written to CORRECTED_DATA. "
                    "A table solved on another set (a split, a difmapy self-calibration) is matched by antenna "
                    "name, and --gainfield names are those of the table's fields.")
    p_apply.add_argument("paths", nargs="+", metavar="MS|CALTABLE",
                         help="The measurement set and the calibration table(s), in any order")
    p_apply.add_argument("--callib", metavar="FILE", help="Existing CASA calibration-library file (CASA applycal)")
    for selection in ("field", "spw", "scan"):
        p_apply.add_argument(f"--{selection}", default="", help=f"Comma-separated {selection} selection")
    for selection in ("intent", "timerange", "antenna", "observation"):
        p_apply.add_argument(f"--{selection}", default="",
                             help=f"CASA {selection} selection (CASA applycal: needs --from-data on a set "
                                  "with CORRECTED_DATA)")
    p_apply.add_argument("--from-data", action="store_true",
                         help="Apply to DATA even when CORRECTED_DATA exists (replacing it, as CASA's applycal)")
    p_apply.add_argument("--parang", action="store_true",
                         help="Apply the parallactic-angle correction (off without it, as in CASA; for data that "
                              "are not calibrated yet)")
    p_apply.add_argument("--applymode", help="calflagstrict (default), calflag or calonly")
    p_apply.add_argument("--flagbackup", action=argparse.BooleanOptionalAction, default=None,
                         help="Back up flags before applying calibration")
    p_apply.add_argument("--gainfield", nargs="+", help="Per-table gain field(s); one broadcasts")
    p_apply.add_argument("--interp", nargs="+", help="Per-table interpolation mode(s); one broadcasts")
    p_apply.add_argument("--spwmap", nargs="+", help="Per-table comma-separated SPW mappings; one broadcasts")
    p_apply.add_argument("--calwt", nargs="+", help="Per-table true/false weight calibration; one broadcasts")
    p_apply.add_argument("-v", "--verbose", action="store_true", help="Verbose (DEBUG) logging")

    sub.add_parser(
        "summary", parents=[common], formatter_class=RichHelpFormatter,
        help="Import the data and print an observation summary"
    )

    p_exp = sub.add_parser(
        "export", parents=[common], formatter_class=RichHelpFormatter,
        help="Export the imported data to another format (dask-ms zarr store, UVFITS)"
    )
    p_exp.add_argument("--format", choices=["daskms", "dask-ms", "uvfits"], default="daskms",
                       help="Output format; default daskms (lazy zarr store, distributed-ready)")
    p_exp.add_argument("--output", help="Output path; default <work_dir>/<code>.zarr")

    p_rep = sub.add_parser(
        "report", parents=[common], formatter_class=RichHelpFormatter,
        help="Build the HTML dashboard (<work_dir>/html/index.html) from the plots and state on disk"
    )
    p_rep.add_argument("--open", action="store_true", help="Open the dashboard in the default browser")
    p_ai = sub.add_parser(
        "ai", parents=[common], formatter_class=RichHelpFormatter,
        help="AI mode: pre-diagnostic of the raw data, Tsys assessment, distribution tests of the calibrated data, "
             "the expert rules, and the small model (train / predict)"
    )
    p_ai.add_argument("actions", nargs="*", choices=AI_ACTIONS + [[]], default=[], metavar="ACTION",
                      help="prediagnose (raw data + Tsys, needs only the import and the a-priori flags), tsys (the "
                           "Tsys plan), calibrated (residual antenna gains of the corrected data), flag (distribution "
                           "flags; with --dry-run only the list), rules (print the rule base), train (fit the model "
                           "on the shipped + this project's annotated features), predict (model labels for this "
                           "project's features). Default: prediagnose")
    p_ai.add_argument("--dry-run", action="store_true", help="ai flag: write the flag list and report, apply nothing")
    p_ai.add_argument("--features", nargs="*", default=[], help="ai train: extra feature files (JSONL)")
    p_comb = sub.add_parser(
        "combine", parents=[common], formatter_class=RichHelpFormatter,
        help="Combine the calibrated epochs of a campaign (several -p codes): joint phase-calibrator model, "
             "per-epoch refinement, combined images (<campaign dir>/combined)"
    )
    del p_comb
    p_nb = sub.add_parser(
        "notebook", parents=[common], formatter_class=RichHelpFormatter,
        help="Write the interactive Jupyter notebook (<work_dir>/<code>.ipynb) describing the reduction so far"
    )
    p_nb.add_argument("--open", action="store_true", help="Launch JupyterLab on the notebook")
    p_nb.add_argument("--link", action="store_true",
                      help="Link the plots by relative path instead of embedding them: a small notebook that has "
                           "to stay in the work directory")
    p_mon = sub.add_parser(
        "monitor", formatter_class=RichHelpFormatter,
        help="Follow a pipeline run in a terminal display (one in progress, or look back at one that ended)",
        description="Shows the steps of the run as cards (progress, warnings, errors), what the observation is "
                    "(network, band, bit rate, sources, antennas and their subbands, phase centres) and the files "
                    "it produced. It reads the working directory, so it follows a run started anywhere.")
    p_mon.add_argument("work_dirs", nargs="*", metavar="WORK_DIR",
                       help="Working directory of the project (default: ./CODE for -p CODE, else the current one)")
    p_mon.add_argument("-p", "--project", nargs="+", default=[], help="Project code(s): their ./CODE directories")
    from .agent_skills import AGENT_DIRS
    p_sk = sub.add_parser(
        "skills", formatter_class=RichHelpFormatter,
        help="The VLBI data-reduction skills for coding agents (Devin, Claude Code, Codex, Cursor, Copilot): "
             "list, show, path, install",
        description="vlbipy ships agent skills on VLBI data reduction (reduce-vlbi-data, reduce-vlbi-vlbipy, "
                    "reduce-vlbi-casa, reduce-vlbi-aips). 'list' shows them and whether the agent's copy is current; "
                    "'show NAME' prints a SKILL.md; 'path [NAME]' prints where they are; 'install [NAME ...]' copies "
                    "them (or links them, --link) to the agent's skills directory.")
    p_sk.add_argument("action", nargs="?", default="list", choices=SKILLS_ACTIONS, help="Default: list")
    p_sk.add_argument("names", nargs="*", metavar="NAME", help="Skill name(s); default: all")
    p_sk.add_argument("--agent", choices=list(AGENT_DIRS), default="agents",
                      help="Whose skills directory: agents (~/.agents/skills, the open standard read by Codex, "
                           "Devin and others; default), devin, claude, cursor, copilot, windsurf")
    p_sk.add_argument("--project", metavar="DIR",
                      help="Install into the project DIR (e.g. DIR/.agents/skills) instead of the home directory")
    p_sk.add_argument("--link", action="store_true",
                      help="Symbolic links into the installed vlbipy instead of copies (follow an editable install)")
    p_sk.add_argument("--force", action="store_true",
                      help="Replace skills of the same name that vlbipy did not install")
    p_sk.add_argument("-v", "--verbose", action="store_true", help="Verbose (DEBUG) logging")

    parser.epilog = _options_epilog(sub, common)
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
    return VLBIObs(args.project, network=args.network, backend=args.backend, target=args.target,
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
    note = "Any of these can be given to --from-step: that step and everything after it is re-run."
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
    obs.run(force=args.force, scratch=args.scratch,
            from_step=getattr(args, 'from_step', '') or '',
            restore_flags=bool(getattr(args, "restore_flags", False) or args.scratch))
    return 0


def _cmd_import(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Import: download the raw data if missing, import to MS if missing, print the summary."""
    obs.import_data(force=args.force)
    print(obs.summary())
    return 0


def _cmd_calibrate(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Calibration: the full chain, or only the steps given via --steps."""
    obs.import_data(force=False)
    if args.steps:
        for step in args.steps:
            logger.info("calibrate: running step {}", step)
            getattr(obs.calibrate, step)(force=args.force)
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
            logger.info("flag: running step {}", step)
            if step == "smart-outliers":
                overrides = {k: v for k, v in (("sigma", args.sigma), ("antenna_sigma", args.antenna_sigma)) if v}
                if args.no_phases:
                    overrides["use_phases"] = False
                obs.flag.smart_outliers(args.field or None, stage="manual", column=args.column, dry_run=args.dry_run,
                                        force=True, **overrides)
                continue
            getattr(obs.flag, step)(force=args.force)
    elif not args.flagfile:
        obs.flag(force=args.force)
    return 0


def _cmd_image(obs: VLBIObs, args: argparse.Namespace) -> int:
    """Imaging: clean each requested target (or all configured targets)."""
    obs.import_data(force=False)
    robust = args.robust if args.robust else obs.config.get("imaging", {}).get("robust", [0])
    targets = args.target or [s.name for s in obs.sources.targets]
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
    """Export the imported data: dask-ms zarr store (default) or per-source UVFITS."""
    from pathlib import Path

    obs.import_data(force=False)  # ensure the data is imported first
    if args.format == "uvfits":
        for observation in obs.observations:
            print(observation.export.uvfits())
        return 0

    # dask-ms zarr store: converted from the measurement set unless it already exists.
    from .backends.dask_ms import ms_to_daskms
    for observation in obs.observations:
        backend = observation._backend
        if not hasattr(backend, "ms_path"):
            logger.error("the {} backend has no measurement set to convert; "
                         "use --backend casa or dask-ms", backend.kind)
            return 1
        store = Path(args.output) if args.output else Path(observation.work_dir) / \
            f"{observation.project_code}.zarr"
        if store.is_dir():
            logger.info("dask-ms store {} already exists", store)
        else:
            ms_to_daskms(backend.ms_path(observation.project_code), store)
        print(store)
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
             "calibrate": _cmd_calibrate, "flag": _cmd_flag,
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
    # Default form: `vlbipy -p CODE ...` (no subcommand) is treated as `vlbipy pipeline ...`.
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help", "--version"):
        argv.insert(0, "pipeline")

    # `--list-steps` needs no project: without one, print the plain list before -p is required.
    if "--list-steps" in argv and argv[0] in ("pipeline", "run") and not {"-p", "--project"} & set(argv):
        return _cmd_list_steps(None)

    parser = build_parser()
    args = _relocate_selectors(parser.parse_args(argv))
    # --scratch resets and re-runs: the former --force flag aliases it (not every subcommand has it)
    args.force = getattr(args, "force", False) or getattr(args, "scratch", False)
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
