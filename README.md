# vlbipy

Backend-agnostic VLBI data calibration and imaging pipeline.

**Work in progress.** The calibration chain runs end to end and produces
calibrated, per-source data; imaging and self-calibration run through difmapy
on the dask-ms backend. See [Status](docs/usage/status.md) for the honest
inventory of what works.

Aims to support **EVN**, **VLBA**, and **LBA** observations through different
backends — **CASA**, **dask-ms** (the CASA backend with the calibration
solvers replaced by fast, parallel numpy ones), or **AIPS** (via ParselTongue)
— selectable at runtime. CASA and dask-ms are implemented today; AIPS is a
stub.

## Installation

Requires Python >= 3.12.

```bash
# difmapy (imaging and self-calibration) first: it is required and not on PyPI yet.
# It is compiled during the installation, which needs Rust (https://rustup.rs)
pip install git+https://github.com/bmarcote/difmapy

# Core, with the CASA backend; every run also writes its notebook (<code>.ipynb)
pip install .

# The same, named explicitly
pip install ".[casa]"

# With numba, which speeds up the calibration of the dask-ms backend
pip install ".[casa,daskms]"

# To open and run the notebook (JupyterLab, widgets, plotly)
pip install ".[notebook]"

# Everything (CASA + AIPS + dask-ms + notebook)
pip install ".[all]"
```

## Usage

vlbipy exposes the same pipeline three ways — CLI, a full-pipeline call, or
step-by-step from Python — all driving the same `VLBIObs` object, so a run
started on the command line can be inspected and continued from Python.

### CLI

```bash
# Import (download if needed) + calibrate + flag + export, end to end
vlbipy pipeline -p rsm07 -n EVN -t 3C395 --phasecal J1848+3219 --fringe-finder 3C345

# The same, followed in a terminal display (steps, the observation, the files made);
# `vlbipy monitor rsm07` follows a run started anywhere, or looks back at one
vlbipy pipeline -p rsm07 -n EVN -t 3C395 --phasecal J1848+3219 --fringe-finder 3C345 --tui

# Or run individual stages (the roles and the backend are those of the previous run)
vlbipy import -p rsm07 -t 3C395 --phasecal J1848+3219 --fringe-finder 3C345
vlbipy flag apriori quack -p rsm07
vlbipy calibrate a_priori instrumental apply -p rsm07
vlbipy plot corners spectrum -p rsm07
vlbipy selfcal -p rsm07
vlbipy image -p rsm07
vlbipy export -p rsm07

# Just the summary
vlbipy summary -p rsm07

# Part of the pipeline: up to a step, from a step, or both
vlbipy pipeline -p rsm07 --list-steps
vlbipy pipeline -p rsm07 --to-step a_priori
vlbipy pipeline -p rsm07 --from-step bandpass --to-step apply
vlbipy pipeline -p rsm07 --scratch
```

`vlbipy --help` lists the commands; `vlbipy COMMAND -h` shows the options most
runs need, and `vlbipy COMMAND --help-all` every one.

### Python API

The full pipeline, run from Python:

```python
from vlbipy import VLBIObs

obs = VLBIObs("rsm07", network="EVN", work_dir="rsm07",
              target="3C395", phasecal="J1848+3219", fringe_finder="3C345")
obs.run()
```

Or drive it interactively, inspecting each result before deciding the next
step — the mode most useful while working out what a dataset needs:

```python
from vlbipy import VLBIObs

obs = VLBIObs("rsm07", network="EVN", work_dir="rsm07",
              target="3C395", phasecal="J1848+3219", fringe_finder="3C345")

# Locate or download the raw data (FITS-IDI + .antab + .uvflg for EVN), import, read metadata
obs.import_data()
print(obs.summary())

# Flag the observatory .uvflg + autocorrelations, then a-priori amplitude calibration
obs.flag.apriori()
obs.calibrate.a_priori()

# Look at the raw data, then trim the slewing time and the strong outliers
obs.plot.diagnostics(column="data")
obs.flag.quack()                    # [flagging].quack_antennas / quack_interval, or measured
obs.flag.initial()                  # tfcrop on the calibrators, per baseline

# Instrumental calibration: antenna/scan selection, then SBD -> MBD -> bandpass -> SBD -> MBD
antennas, scans = obs.calibrate.select_calibration_data()
obs.calibrate.instrumental()
obs.flag.edges()                    # edge channels measured from the bandpass
obs.calibrate.apply(force=True)

# Look at what came out
obs.plot.spectrum(field="3C345", scans=scans)
obs.plot.caltables()
[t.cal_type for t in obs.gaintables]   # ['tsys', 'gc', 'bpass', 'sbd2', 'mbd']

# Finish: outlier flagging, re-solve, reweight, per-source export
obs.flag.outliers()
obs.calibrate.second_pass()
obs.calibrate.scalar_bandpass()
obs.calibrate.apply(force=True)
obs.calibrate.reweight()            # statwt; then flag + re-solve once more
obs.export.per_source()
obs.flag.statistics()
```

Namespaces are discoverable — calling one runs its sensible default, and it
lists its own methods so a typo never turns into a silent `NotImplementedError`:

```python
obs.calibrate            # <CalibrateNamespace operations: a_priori, apply, ...>
obs["rsm07"]._backend.capabilities()
```

Full walkthrough, including the object model and where files are written:
[Interactive Python](docs/usage/python.md).

## AI mode

The pipeline diagnoses its own data (`vlbipy.ai`, on by default): before calibration it reads the raw data
with the a-priori flags only and reports per antenna sensitivity drops, scan-to-scan scatter and whether each
Tsys series is real (checked against the raw amplitudes); it repairs the Tsys table accordingly (noisy hands,
spurious subband levels, absorption, adaptive smoothing); after calibration it flags whatever departs from the
noise distribution (Rice amplitudes, von Mises phases, one level per subband). Every decision is a labelled
feature row; a small numpy decision forest trained on them ships with the package.

```bash
vlbipy ai -p EB104G                 # pre-diagnostic of the raw data and the Tsys plan
vlbipy ai flag --dry-run -p EB104G  # distribution flags of the calibrated data, list only
vlbipy ai rules -p any              # the expert rules and the experiments behind them
```

See [AI mode](docs/usage/ai.md).

## Skills for AI coding agents

vlbipy ships agent skills on VLBI data reduction - the science of every step (`reduce-vlbi-data`), running and
reviewing vlbipy (`reduce-vlbi-vlbipy`), and the CASA and AIPS commands (`reduce-vlbi-casa`, `reduce-vlbi-aips`) -
for Devin, Claude Code, Codex, Cursor, Copilot and others:

```bash
vlbipy skills install                  # ~/.agents/skills; --agent claude|devin|cursor|copilot|windsurf, --project DIR
```

See [AI coding agents](docs/usage/agents.md).

## Configuration

Configuration uses a three-layer cascade (later overrides earlier):

1. **`defaults.toml`** — built-in defaults (`src/vlbipy/templates/defaults.toml`)
2. **User input file** — project-specific TOML file, or a `dict` passed to `VLBIObs(config=...)`
3. **Constructor/CLI arguments** — explicit overrides

```toml
[global]
project = "rsm07"
observatory = "EVN"
reference_antenna = ["EF"]

[sources]
fringe_finders    = ["3C345"]
phase_calibrators = ["J1848+3219"]
targets           = ["3C395"]

[calibration.mbd]
solint = "30s"
minsnr = 4.0
```

See [Configuration](docs/configuration.md) for the full reference.

### Modelfit-first imaging and self-calibration

Difmapy imaging defaults to a **single circular Gaussian fitted directly to the visibilities**.
Calibrators remain parametric throughout phase self-calibration, Bayesian amplitude calibration and
joint-epoch model refinement; Bayesian model comparison does not include CLEAN candidates. Targets
and check sources also start with one fitted component, without target self-calibration. The same
visibility-fitted model is restored at each requested Briggs weighting, with untouched residuals added.
A failed fit is reported, never silently replaced by CLEAN. CLEAN remains an explicit opt-in.

```toml
[imaging]
method = "modelfit"
max_components = 1
epoch_workers = "auto"
epoch_memory_fraction = 0.6
```

Increasing `max_components` permits additional Gaussian components only when significant positive
residuals and an improved fit support them. Each independent epoch receives the full available CPU
thread allowance in a fresh process; a memory-aware batch queue limits how many epochs run together.
Existing CLEAN-derived or unverified self-calibration/joint tables are rejected under the new policy:
rebuild from pre-selfcal data with `--scratch` rather than mixing old gains with new model fits.
Already-running processes retain their previous code and native library until restarted.

### Fast calibration (dask-ms backend)

The `dask-ms` backend is the CASA backend (import, flagging, imaging, plotting
and export are still CASA) with the calibration engine replaced by numpy
solvers that read and write the measurement set directly from parallel worker
processes: fringe fitting (single-band delay, multi-band delay, the per-scan
SNR survey), `bandpass`, `gaincal` and `applycal`. Select it in the
configuration file, or with `--backend dask-ms` on the command line.
Imaging and self-calibration always run in difmapy under this backend
(installed by the `daskms` extra); a request for `tclean` or `wsclean` is
redirected to it:

```toml
[global]
backend = "dask-ms"
```

Measured on the RSM07 test observation (EVN, 14 antennas, 4 subbands x 64
channels, 1.4 M rows, 2.8 h; 12-core desktop, warm page cache; CASA 6.7.3):

| Step (same call, same data) | CASA task | dask-ms backend | speed-up |
|---|---|---|---|
| Single-band delay, 1 scan (fringefit) | 7-8 s | 0.2 s | ~40x |
| Multi-band delay, 33 scans (fringefit, combine=spw, dispersive) | 87-103 s | 1.3-1.6 s | ~65x |
| SNR survey, 63 scans (fringefit) | 237-278 s | 2.5-3.3 s | ~85x |
| Bandpass, 1 scan | 1.7-2.0 s | 0.3 s | ~6x |
| Scalar bandpass (gaincal calmode='a', whole phase calibrator) | 19-23 s | 1.3-1.6 s | ~14x |
| applycal, 3 fields, 8 tables | 72 s | 8-14 s | 5-9x |

The solvers write ordinary CASA calibration tables, so `casa` and `dask-ms`
can be mixed on the same working directory. Against CASA on RSM07: `applycal`
gives identical flags and corrected visibilities equal to within 4e-4
(relative, worst case); fringe fits detect and flag the same solutions, with
delays agreeing to about 0.1 ps (median); bandpass amplitudes agree within
about 0.1% and gain amplitudes within about 1%. There are a few known
differences (the reference frequency of multi-band delay rates, the SNR
column of fringe tables, a constant bandpass phase per antenna and subband);
see [Backends](docs/backends/index.md#the-dask-ms-backend) for these, the
configuration, and the cases that fall back to the CASA task.

## Pipeline steps

`VLBIObs.run()` chains these namespace operations, in order (each is also
callable on its own, and resumable via a `.pipeline_state.json` in the
working directory):

| Namespace call | What happens |
|---|---|
| `import_data` | find or download FITS-IDI + `.antab`/`.uvflg`; import to a Multi-MS; read metadata |
| `flag.apriori` | observatory `.uvflg` flags + autocorrelations |
| `calibrate.a_priori` | Tsys + gain curve (+ ACCOR and EOP for VLBA/LBA), de-spiked |
| `plot.diagnostics(column="data")` | raw data: scan SNR, cross-correlations, spectra, time series, corners, radplot, uv coverage |
| `flag.quack` | slewing time per antenna (configured, or measured when not) |
| `flag.initial` | tfcrop on the calibrators, per baseline, strong outliers only |
| `calibrate.instrumental` | antenna/scan selection, then SBD -> MBD -> bandpass -> SBD -> MBD |
| `flag.edges` | subband edge channels, measured from the bandpass |
| `flag.outliers` | per-baseline robust outlier flagging on calibrated data |
| `calibrate.second_pass` | re-solve the full chain on the now-flagged data |
| `calibrate.scalar_bandpass` | one amplitude per antenna/subband, levelling the subbands |
| `calibrate.reweight` | `statwt`; then `flag.outliers` and a third pass of the chain |
| `plot.diagnostics(column="corrected")` | the same plots on the calibrated data |
| `export.per_source` | split per source; UVFITS export |
| `flag.statistics` | flagged fraction per antenna / subband, over observable data only |
| imaging | *not implemented yet* (skipped with a warning) |

See [Pipeline Workflow](docs/pipeline.md) for the detail behind each step.

## Architecture

```
src/vlbipy/
├── vlbiobs.py          # VLBIObs — the public entry point (one project, or a campaign)
├── observation.py       # Observation — per-project state, backend, namespaces
├── namespaces/          # import_data, calibrate, flag, plot, clean, selfcal, export
├── models.py             # Data model (Antenna, Source, FreqSetup, Scan, CalTable, ...)
├── config.py             # Three-layer TOML config loading
├── cli.py                 # CLI entry point (one subcommand per stage)
├── _version.py            # __version__, read from pyproject.toml (never hard-coded)
├── sources.py             # SourceSet: roles, phase referencing
├── state.py               # Persisted step state (resume / --from-step / --scratch)
├── plotting.py            # Diagnostic plots
├── diagnostics.py         # Scan/quality statistics, summaries
├── fitsidi.py              # FITS-IDI discovery and inspection
├── backends/
│   ├── base.py             # Abstract interfaces (DataOps, CalibrationOps, FlagOps, PlotOps, ImagingOps, ExportOps)
│   ├── casa.py              # CASA backend (casatools/casatasks) — implemented
│   ├── dask_ms.py           # dask-ms backend — CASA + fast numpy calibration (fringe fit, bandpass, gaincal, applycal)
│   ├── aips.py               # AIPS backend (ParselTongue) — stub
│   └── dummy.py               # In-memory synthetic backend, no external dependency
├── solvers/                # numpy calibration engine of the dask-ms backend (worker pool, MS I/O, solvers, applycal)
├── observatories/
│   ├── evn.py               # EVN: archive download, ANTAB append, .uvflg
│   ├── vlba.py                # VLBA specifics
│   └── lba.py                  # LBA specifics
└── templates/               # defaults.toml
```

## Documentation

Full docs (getting started, usage, configuration, observatories, backends,
API reference) are built with [Zensical](https://zensical.org/) from `docs/`:

```bash
pip install zensical "mkdocstrings[python]"
zensical build     # -> site/
zensical serve      # live preview
```

## License

GNU General Public License v3.0 (see [LICENSE](LICENSE)).
