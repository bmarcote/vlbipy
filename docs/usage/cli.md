# Command line

The CLI runs the whole pipeline, part of it, or one stage at a time, so you can
inspect the products before going on. Every subcommand takes the same project
and source arguments.

```bash
vlbipy <command> -p <project> [-t TARGET] [--phasecal NAME] [--fringe-finder NAME] [--check-source NAME]
```

| Command | Purpose |
|---|---|
| `pipeline` (or `run`) | the whole pipeline, or part of it (see [below](#controlling-what-re-runs) and [Full pipeline](pipeline.md)) |
| `import` | download / import raw data and read metadata |
| `flag` | flagging steps: `apriori`, `autocorr`, `tsys_excess`, `quack`, `initial`, `tfcrop`, `weak_polarizations`, `edges`, `aoflagger`, `outliers`, `smart-outliers`, `phaseref_gaps` |
| `calibrate` | calibration steps: `a_priori`, `scan_snr`, `instrumental`, `initial_calibration`, `fringefit`, `bandpass`, `apply`, `second_pass`, `scalar_bandpass`, `reweight`, `write_corrected` |
| `selfcal` | the self-calibration stage: the calibrators with difmapy, their gains to the targets |
| `image` | image the sources (`-t` names some) |
| `export` | UVFITS of the calibrated data of every source, next to its measurement set in `calibrated_data/` |
| `summary` | print the observation summary |
| `plot` | produce diagnostic plots |
| `report` | rebuild the HTML report and `summary.md` from the products on disk (see [below](#the-report)) |
| `notebook` | write the reduction notebook `<work_dir>/<code>.ipynb` (see [below](#the-reduction-notebook)) |
| `monitor` | follow a run in a terminal display, or look back at one (see [below](#following-a-run-in-the-terminal)) |
| `applycal` | apply calibration tables to any measurement set (see [below](#applying-tables-to-any-measurement-set)) |
| `combine` | combine the calibrated epochs of a campaign |
| `ai` | the AI mode (see [AI mode](ai.md)) |
| `skills` | the agent skills (see [Agents](agents.md)) |

The help has two levels. `vlbipy -h` lists the commands; `vlbipy COMMAND -h`
shows the options most runs need and names the others, which
`vlbipy COMMAND --help-all` describes (`vlbipy --help-all` lists those of
every command).

A command that is not given a backend, network or source roles uses those of
the previous run of the project (`.project.json`): after
`vlbipy run -p rsm07 --backend dask-ms ...`, `vlbipy export -p rsm07` works on
the same data. `vlbipy image -t NAME` only names the sources to image: the
roles stay as they were.

`vlbipy --version` prints the installed version, which is the `version` written
in `pyproject.toml`.

Proprietary data needs the archive credentials. `--username`, `--password` and
`--obsdate` (the observing date for the archive, normally found on its own) are
accepted by every subcommand, not only `import`: `run`/`pipeline` (and any step
that finds no data on disk) download it first.

```bash
vlbipy run -p eg078b -t J1234+5678 --username eg078b --password '...'
```

They can also go in the configuration (`[import] username`, `password`,
`obsdate`). The password is never written to `<work_dir>/.project.json`.

The import options `--files` (explicit FITS-IDI files or a glob pattern) and
`--replace-tsys` (use the `.antab` even when the data carry Tsys/GC tables already)
are common to every subcommand too, as `[import] files` and `replace_tsys`.
They act only when the data are imported: on a project already imported, add
`--from-step import_data`.

```bash
vlbipy pipeline -p eg078b --replace-tsys --from-step import_data
```

## A worked reduction

```bash
# 1. Import: finds FITS-IDI locally or downloads from the EVN archive,
#    fetches .antab / .uvflg, imports, and prints the observation summary.
vlbipy import -p rsm07 -t 3C395 --phasecal 'J1848+3219' --fringe-finder '3C345'

# 2. Observatory flags plus autocorrelations, then the a-priori amplitude
#    calibration (Tsys + gain curve), de-spiked and plotted.
vlbipy flag apriori -p rsm07
vlbipy calibrate a_priori -p rsm07

# 3. Instrumental calibration: antenna/scan selection, then SBD -> fringe fit ->
#    bandpass -> SBD -> fringe fit; the band edges; apply.
vlbipy calibrate instrumental -p rsm07
vlbipy flag edges -p rsm07
vlbipy calibrate apply -p rsm07

# 4. Diagnostics, self-calibration, images, and the calibrated data as UVFITS.
vlbipy plot corners spectrum -p rsm07
vlbipy selfcal -p rsm07
vlbipy image -p rsm07
vlbipy export -p rsm07
```

After the first command the source roles and the backend come from the
previous run, so the later ones need only `-p`. A step that is done already is
skipped (`--force` runs it again); `calibrate apply` applies again whenever the
calibration chain changed since it was last applied. The pipeline does more
between these steps (flagging on the calibrated data, a second and third
calibration pass, new weights): `vlbipy run --to-step STEP` runs it up to any
step.

## Applying tables to any measurement set

`vlbipy applycal` applies calibration tables to a measurement set without a
project: a self-calibration table from difmapy, or a table solved on another
set. The set and the tables can be given in any order.

```bash
vlbipy applycal GL048.mms selfcal/GL048.J1305-1033.phase
vlbipy applycal sbd.K bpass.B target.ms --interp linear nearest,linear --gainfield J1305-1033 ''
```

- On a set that has CORRECTED_DATA, the tables are applied **on top of it**:
  their corrections multiply what the column holds, their flags are added and
  the weights are scaled. Without one, they are applied to DATA and written
  to a new CORRECTED_DATA, as CASA's `applycal` does. `--from-data` forces
  the latter on a set that has the column, replacing it.
- The parallactic-angle correction is off by default, as in CASA: tables
  applied this way usually go on calibrated data (CORRECTED_DATA, or the
  DATA of a split), which have it already. `--parang` turns it on for data
  that are not calibrated yet.
- A table solved on another set (a split, another epoch) is matched to this
  one by antenna name, and `--gainfield` names the table's own fields.
- `--gainfield`, `--interp`, `--spwmap` and `--calwt` take one value per table
  (one value is used for all); `--field`, `--spw` and `--scan` restrict what
  is corrected. The `--intent`, `--timerange`, `--antenna` and
  `--observation` selections and `--callib` go through CASA's `applycal`,
  which always starts from DATA (`--from-data` is then required on a set
  with CORRECTED_DATA).

## Controlling what re-runs

Steps already recorded as complete are skipped:

```bash
vlbipy run -p rsm07 --list-steps                             # the steps in order, and which ones are done
vlbipy run -p rsm07 --to-step a_priori                       # stop once a_priori is done
vlbipy run -p rsm07                                          # go on from there to the end
vlbipy run -p rsm07 --from-step bandpass --to-step apply     # do bandpass and the steps after it again, up to apply
vlbipy run -p rsm07 --scratch                                # forget all progress, reset the data and run again
```

`--from-step` invalidates that step and everything after it. `--to-step` stops
once its step is done; the steps a stage runs as one piece end together (the
instrumental calibration: the delays, the fringe fit and the bandpass), and a
step the project does not need stops the run at the end of its stage. The
per-source steps (self-calibration, imaging) come after every step of the list:
`--to-step split` stops before imaging. `--restore-flags` starts from the flags
the first step to run had last time (implied by `--scratch`); `--force` on the
pipeline is the same as `--scratch`, and on a single step (`vlbipy calibrate
fringefit --force`) it runs that step again.

Flags only accumulate, so `--from-step` alone re-runs on the flags the previous run's later steps left. Every step
keeps the flags it starts from as a CASA flag version (`<ms>.flagversions/flags.pipeline_<step>`, written only when
they changed since the previous step; `[flagging].snapshots = false` turns this off), and `--restore-flags` puts
back those of the step the run starts from.

## The ionosphere

Below 8 GHz (`[calibration].ionos_max_ghz`) the fringe fit also solves for the dispersive (ionospheric) delay,
because at those frequencies the residual delay is genuinely frequency-dependent
and fitting a single non-dispersive delay leaves phase behind. Above 8 GHz it is
skipped — the effect is negligible there and the extra free parameter only costs
SNR. Every run logs which way it went. To turn it off regardless of frequency:

```bash
vlbipy run -p rsm07 -t 3C395 --no-ionos
```

Because state persists in `.pipeline_state.json`, stopping and resuming days
later works, and so does mixing the CLI with a Python session on the same
project directory. The calibration chain itself is persisted alongside it in
`.caltables.json`, so a resumed step solves on top of the tables the earlier
steps produced rather than starting from uncalibrated data. Resuming from a step
drops the tables that step and the ones after it had produced, since they are
about to be re-derived.

## The report

```bash
vlbipy report -p rsm07            # rebuild <work_dir>/html/ and <work_dir>/summary.md
vlbipy report -p rsm07 --open     # ... and open the overview in the browser
```

The same report is written at the end of every `run`. It is built from the
products and caches on disk, so it can be rebuilt after the measurement set
has been deleted. `html/` links the plots by relative path and has to stay
next to `plots/` and `images/`.

| Page | Content |
|---|---|
| Overview | observation setup, **general comments**, antennas (subbands, data health), sources, scans with the fringe SNR of every antenna |
| Diagnostics | three sub-tabs on the raw data: auto-correlations and cross-correlations of the diagnostic scans, and the **time evolution** of the whole observation |
| Calibration | the calibration chain, the **amplitude corrections** of the self-calibration, every calibration-table plot, calibrated calibrator data |
| Final results | per source: downloads, uv coverage, radplots, spectra, light curves, images |

**General comments** lists what the reduction found, and opens `summary.md`
as well: which scan the instrumental delay was solved on and which antennas
were solved there; per antenna, missing data or missing fringes with their UTC
range and scan numbers, a partial band, a dead polarization, heavy flagging,
amplitude corrections beyond 10% (and corrections the self-calibration could
not constrain); per source, the detection and image statistics; and the
warnings the pipeline raised during the run (kept in `.run_warnings.json`).
Before the pipeline has run, `summary.md` only says that the section is still
to come.

**Amplitude corrections** is one table per self-calibrated source: the factor
the difmapy gscale applied to each antenna in each subband (1.00 = unchanged),
green within 10%, orange within 30%, red beyond, with the median over the
subbands the antenna has a solution in as the last column.

**Time evolution** shows the raw amplitude and phase against time on every
baseline to a reference antenna, coloured by source, vector-averaged over the
central channels of one subband, with the two parallel hands side by side. A
second reference antenna (the one with the highest fringe SNR) is added when
the first did not observe the whole time or has stretches without data or
fringes, and a second subband when not every antenna recorded the first.

## Following a run in the terminal

```bash
vlbipy run -p rsm07 -t 3C395 --phasecal J1848+3219 --fringe-finder 3C345 --tui
vlbipy monitor rsm07              # a run started elsewhere (nohup, another terminal), or one that ended
vlbipy monitor -p es116a es123a   # several projects: n switches between them
```

`--tui` runs the pipeline in a process of its own and shows it as it goes:

- every step is a card, grouped by stage and laid out in as many columns as
  the terminal allows: its title, what it does, a progress bar while its jobs
  run, its latest log line, and the warnings or the error it left. A card is
  marked done, running, to do, or done in an earlier run (with `--from-step`);
  steps the project does not need are hidden (`a` shows them). A step that
  runs several times (`apply`, after every solve) counts its runs;
- the column on the right describes the observation as the pipeline learns it:
  experiment and network, date and time, band, frequency and wavelength, bit
  rate (2-bit sampling), subbands and channels, the sources and their roles,
  the antennas with the subbands each recorded, those without data or signal,
  how much is flagged, and the other phase centres when there are any;
- when the run ends, a panel at the bottom lists what it produced: the
  overview page (`html/index.html`) to open in a browser, the notebook, the
  calibrated measurement set(s), the calibrated data of every source
  (`calibrated_data/`, UVFITS and measurement sets) and the FITS images.

`q` asks, while the pipeline runs, whether to leave it running (follow it again
with `vlbipy monitor`) or stop it; `s` stops it, `f` stops following the step
that runs, `n` switches project. Every `vlbipy run` writes the events the
display reads to `<work_dir>/.vlbipy_live.jsonl` (rewritten at each run), so
`vlbipy monitor` works for any run, started with `--tui` or not. From Python,
`vlbipy.live.start_run([(code, work_dir)])` does the same for a run of a script
or a notebook.

## The reduction notebook

```bash
vlbipy notebook -p rsm07          # write <work_dir>/rsm07.ipynb and print its path
vlbipy notebook -p rsm07 --open   # ... and launch JupyterLab on it
vlbipy notebook -p rsm07 --link   # link the plots instead of embedding them
```

The same notebook is written after the import and at the end of every `run`. It
needs no kernel to be read: each step that ran is a section with what it did,
its status and the plots it produced, followed by the calibrated data (uv
coverage, radplots, spectra, light curves, images). The plots are embedded, so
the notebook is self-contained (typically 10–30 MB) and can be moved or sent on
its own; it shows them as they were when it was written. `--link` links them by
relative path instead: a small notebook that has to stay next to `plots/`,
`images/` and `selfcal/`. A repeated step overwrites its plots, so a section
always shows the latest ones.

Executing cells is only needed to act on the data: every step has the call that
re-runs it (`FORCE = False` keeps *Run All* safe), and the last sections flag
calibration-table solutions and visibilities interactively and resume the
pipeline. Every run writes it; opening and running it needs the `notebook` extra
(`pip install "vlbipy[notebook]"`: JupyterLab, widgets, plotly).

## Configuration file

Anything settable on the command line — and much that is not — can go in a TOML
file:

```bash
vlbipy run --config rsm07.toml
```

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
solint = "30s"        # tighter than the default for a fast-varying atmosphere
minsnr = 4.0
```

Values resolve in three layers, later winning: built-in defaults → your TOML →
command-line flags. See [Configuration](../configuration.md) for the full list.
