# Configuration

vlbipy uses a **three-layer configuration cascade** where later layers override earlier ones:

1. **`defaults.toml`** — built-in defaults shipped with the package (at `src/vlbipy/templates/defaults.toml`)
2. **User input file** — a project-specific TOML file
3. **CLI arguments** — command-line overrides for quick changes

This design ensures reproducibility (the full configuration is captured in a TOML file) while allowing rapid iteration from the command line.

## Configuration File Format

Configuration files use [TOML](https://toml.io/) syntax. Here is a complete example:

```toml
[global]
project = "EG078B"
observatory = "EVN"          # EVN, VLBA, or LBA
backend = "CASA"             # CASA or AIPS
reference_antenna = ["EF"]   # List of preferred reference antennas (auto-prioritised if empty)
obsdate = "231015"           # YYMMDD format (required for EVN auto-download)
pwd = ""                     # Working directory override; empty = cwd

[sources]
fringe_finders = ["3C345", "4C39.25"]
phase_calibrators = ["J1230+5600"]
targets = ["J1234+5678"]
check_sources = []
polarization_calibrators = []

[import]
scan_gap = 15                # Seconds gap threshold for defining new scans in importfitsidi

[flagging]
flag_autocorrelations = true
edge_channels_fraction = 0.05 # Fallback if the subband edges cannot be measured
outlier_sigma = 5.0          # Robust-sigma cut for per-baseline outlier flagging
outlier_gross_departure = 0.25      # On a baseline with too many outliers, still flag bins this far off
outlier_gross_max_fraction = 0.35   # ... unless they are more than this share of the baseline
bandpass_min_gain = 0.5      # Flag channels whose bandpass is flagged or below this
flag_off_source = true       # Flag antennas while they are still slewing or have dropped out
off_source_level = 0.8       # ... i.e. all their baselines below this fraction of their level
aoflagger_strategy = "default"
tfcrop_winsize = 3
tfcrop_timecutoff = 4.5
tfcrop_freqcutoff = 4.5

[calibration]
parang = true                # Apply parallactic angle correction throughout
ionos = true                 # Solve the dispersive delay below ionos_max_ghz
ionos_max_ghz = 8.0          # The ionosphere matters below this observing frequency
detection_snr = 7.0          # Fringe SNR above which an antenna counts as detected
weak_scan_level = 0.3        # Below this fraction of its own best scan an antenna is not solved on a scan

[calibration.sbd]
solint = "inf"               # Solution interval for the instrumental delay
minsnr = 10.0                # Minimum SNR for a valid fringe-fit solution
channel_fraction = 0.7       # Central channels used (the edges are not yet bandpass-corrected)
zerorates = true             # The instrumental delay is constant in time: do not fit a rate

[calibration.bandpass]
solint = "inf"               # Solution interval (inf = average all)
combine = "scan"             # Combine across scans when solving
minsnr = 3.0
solnorm = true               # Normalise: keep the band shape, not the flux scale

[calibration.mbd]
solint = "inf"               # Solution interval for the global fringe fit
combine = "spw"              # Pool the subbands for sensitivity
minsnr = 5.0
zerorates = false            # Atmospheric residuals vary in time: fit the rate

[selfcal]
enabled = true
selfcal_target = false       # Also self-calibrate target sources
phase_rounds = 4             # Number of phase-only selfcal iterations
ampphase_rounds = 5          # Number of amplitude+phase selfcal iterations
convergence_threshold = 0.05 # Stop if dynamic range improves by < 5%

[imaging]
weighting = "briggs"
robust = [-2, -1, 0, 1, 2]  # Briggs robust values to image at
pixels_per_beam = 10         # Used to auto-compute cell size if not set
niter = 4000                 # CLEAN iterations
threshold_sigma = 3.0        # CLEAN threshold in units of image RMS
search_fov = 1000.0          # mas; dirty map searched for each source before imaging (0 = off)
search_sigma = 8.0           # a peak counts as the source only above this many rms
recentre_min_beams = 10.0    # re-centre only when it is further than this many beams from the centre
deconvolver = "hogbom"
produce_fits = true
produce_png = true

[export]
split_per_source = true
export_uvfits = false        # true: also write a UVFITS copy of each split MS
time_average = "10s"         # Time averaging of the per-source split / UVFITS
channel_average = -1         # Calibrators: -1 = one channel per subband, N = average N, 1 = keep all
target_channel_average = 4   # The same for the target(s)
average_targets = true       # false = split the target(s) at full resolution
```

## Section Reference

### `[global]`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `project` | string | `""` | Project code (e.g. `"EG078B"`) |
| `observatory` | string | `"EVN"` | VLBI network: `EVN`, `VLBA`, or `LBA` |
| `backend` | string | `"CASA"` | Data reduction backend: `CASA` or `AIPS` |
| `reference_antenna` | list[str] | `[]` | Preferred reference antennas in priority order. Auto-selected if empty. |
| `obsdate` | string | `""` | Observation date in YYMMDD format (required for EVN auto-download) |
| `pwd` | string | `""` | Working directory override. Defaults to current working directory. |

### `[sources]`

Source names must exactly match those in the data file. Both the new-style keys below and the legacy aliases (`target`, `phasecal`, `fringefinder`, `polcal`, `checksource`) are supported.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `fringe_finders` | list[str] | `[]` | Fringe finder source names |
| `phase_calibrators` | list[str] | `[]` | Phase calibrator source names |
| `targets` | list[str] | `[]` | Target source names |
| `check_sources` | list[str] | `[]` | Check source names |
| `polarization_calibrators` | list[str] | `[]` | Polarization calibrator source names |

### `[import]`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `scan_gap` | int | `15` | Time gap in seconds that defines a new scan boundary during import |
| `files` | string or list[str] | *(unset)* | Explicit FITS-IDI file(s) or a glob pattern; skips the search on disk and the download |
| `replace_tsys` | bool | `false` | Use the Tsys and gain curves of the `.antab` even when the data carry some already (acts in the import step). The `dask-ms` backend loads them into the measurement set, the CASA backend into the FITS-IDI files |
| `use_embedded_tsys` | bool | `false` | EVN: keep the Tsys/GC tables embedded in the FITS-IDI files (since January 2023) instead of replacing them with the archive `.antab`, fetched when missing (the embedded tables had appending issues) |

### `[flagging]`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `flag_autocorrelations` | bool | `true` | Flag autocorrelation data |
| `tsys_excess_factor` | float | `4.0` | Flag an antenna on the targets while its measured Tsys exceeds this many times its median (bad weather: its SNR and amplitude scale are gone); 0 turns it off |
| `tsys_excess_fields` | string | `"targets"` | `"targets"` (targets and check sources; the calibrators keep the data their self-calibration measures) or `"all"` |
| `edge_channels_fraction` | float | `0.05` | Fraction of channels flagged on each subband edge (used only when the edges are not measured) |
| `quack_interval` | float | `0` | Seconds to flag at the start of every scan for every antenna; `[flagging.quack_antennas]` (`EF = 4`) overrides per antenna; when neither is set the slew is measured from the data |
| `edge_outlier_sigma` | float | `6.0` | MAD sigmas defining the flat interior of a subband when measuring the edges |
| `max_edge_fraction` | float | `0.25` | Never trim more than this fraction from either subband edge |
| `quack_sigma` | float | `2.0` | MADs below the baseline's scan median that count as off-source when measuring the slew |
| `quack_max_seconds` | float | `50.0` | Never trim more than this from a scan start |
| `outlier_sigma` | float | `5.0` | Robust-sigma cut for per-baseline outlier flagging |
| `outlier_gross_departure` | float | `0.25` | A baseline with more outliers than the sigma cut can be trusted on (over 10%) still loses the time bins further than this fraction from its local level |
| `outlier_gross_max_fraction` | float | `0.35` | ... unless those bins are more than this share of the baseline, which is then left untouched and reported |
| `bandpass_min_gain` | float | `0.5` | After the bandpass, channels whose solution is flagged or whose amplitude (subband median = 1) is below this are flagged per antenna and subband |
| `flag_off_source` | bool | `true` | After the first apply, flag antennas while they are not on source: measured per integration on the fringe finders and phase calibrators (one factor per antenna and time sample, so a late antenna is told from a late partner) and transferred to the fainter fields as the time each antenna typically arrives late |
| `off_source_level` | float | `0.8` | An antenna counts as off source when all its baselines sit below this fraction of their own level |
| `aoflagger_strategy` | string | `"default"` | AOFlagger strategy file name |
| `tfcrop_winsize` | int | `3` | Window size for the tfcrop auto-flagger |
| `tfcrop_timecutoff` | float | `4.5` | Sigma cutoff along time axis |
| `tfcrop_freqcutoff` | float | `4.5` | Sigma cutoff along frequency axis |

### `[calibration]`

Settings shared by every calibration step.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `parang` | bool | `true` | Apply the parallactic-angle correction in all calibration steps |
| `refant_snr_select` | bool | `true` | Rank reference antennas from the measured fringe SNR rather than the static preference list |
| `eop_file` | string | `""` | `usno_finals.erp` path for EOP corrections (VLBA/LBA); empty auto-downloads |
| `ionos` | bool | `true` | Solve the dispersive (ionospheric) delay in the fringe fit below `ionos_max_ghz`. Set to `false` (or pass `--no-ionos`) to never solve it. |
| `ionos_max_ghz` | float | `8.0` | Observing frequency below which the ionosphere matters enough to fit |
| `snr_channel_fraction` | float | `0.7` | Central fraction of each subband used by the per-scan SNR survey |
| `snr_max_scans` | int | `24` | Cap on scans fringe-fitted by the survey (`0` = all); it only needs relative SNR |
| `smooth_tsys` | bool | `true` | De-spike the Tsys table after `gencal` |
| `tsys_outlier_sigma` | float | `6.0` | MAD sigmas beyond which a Tsys solution is an outlier |
| `tsys_smooth_passes` | int | `3` | Maximum de-spiking passes |
| `detection_snr` | float | `7.0` | Fringe SNR above which an antenna counts as detected |
| `weak_scan_level` | float | `0.3` | An antenna whose raw amplitude in a scan is below this fraction of its own best scan of that source is not solved on that scan, however well it is detected (`0` = no check) |
| `require_all_subbands` | bool | `true` | Only calibrate on antennas that recorded the whole band |

!!! note "Passing anything the backend accepts"
    Every key in a `[calibration.*]` section below is forwarded verbatim to the
    backend function of the same name, so any parameter that function accepts can
    be tuned from the config file even if it is not listed here.

### `[calibration.sbd]`

Single-band (instrumental) delay. Runs twice: once on the selected fringe-finder
scan, and again as `sbd2` after the bandpass.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `solint` | string | `"inf"` | Solution interval |
| `minsnr` | float | `10.0` | Minimum SNR for a valid solution |
| `channel_fraction` | float | `0.7` | Central fraction of channels used; the edges are not yet bandpass-corrected |
| `zerorates` | bool | `true` | The instrumental delay is constant in time, so do not fit a rate |

### `[calibration.bandpass]`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `solint` | string | `"inf"` | Solution interval |
| `combine` | string | `"scan"` | Axes to combine when solving |
| `minsnr` | float | `3.0` | Minimum signal-to-noise ratio |
| `solnorm` | bool | `true` | Normalise: keep the band shape, not the flux scale |
| `corrdepflags` | bool | `true` | Respect per-correlation flags |
| `bandtype` | string | `"B"` | `B` (per-channel) or `BPOLY` |

### `[calibration.mbd]`

Multi-band delay (global fringe fit). Runs twice: `mbd` and, after the bandpass
and `sbd2`, `mbd2`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `solint` | string | `"inf"` | Solution interval |
| `combine` | string | `"spw"` | Pool the subbands for sensitivity (needs an spw map at apply time) |
| `minsnr` | float | `5.0` | Minimum signal-to-noise ratio |
| `zerorates` | bool | `false` | Atmospheric residuals vary in time, so fit the rate |
| `dispersive` | bool | *auto* | Also solve the dispersive delay. Left unset it follows `[calibration].ionos` and the observing frequency; set it here to decide explicitly. |

#### The dispersive (ionospheric) delay

The ionosphere delays low frequencies more than high ones, so its contribution is
*dispersive*: below roughly 6 GHz the residual is not a single non-dispersive
delay, and fitting one leaves a frequency-dependent phase behind. The fringe fit
therefore solves for the dispersive delay as well whenever the observing
frequency is below `[calibration].ionos_max_ghz`, and skips it above — where the
effect is negligible and the extra free parameter only costs SNR.

The decision is logged on every run, for example:

```
fringefit: observing at 1.658 GHz, below 6 GHz -> will solve for the dispersive (ionospheric) delay
```

To turn it off regardless of frequency:

```toml
[calibration]
ionos = false
```

or on the command line:

```bash
vlbipy run -p rsm07 -t 3C395 --no-ionos
```

### `[calibration.scalar_bandpass]`

A single amplitude per antenna and subband for the whole run, solved on the phase
calibrator — it levels the subbands relative to one another (the equivalent of
Difmap's per-antenna gain corrections).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `solint` | string | `"inf"` | One solution for the whole run |
| `combine` | string | `"scan"` | Axes to combine when solving |
| `minsnr` | float | `3.0` | Minimum signal-to-noise ratio |
| `solnorm` | bool | `true` | Keep the a-priori flux scale; level the subbands only |

### `[calibration.autocorr_level]`

The correlator normalises every integration and subband by the autocorrelation power, so interference lowers
the amplitude of the clean channels too, and the a-priori calibration restores it only where the measured Tsys
rose with exactly that power. Part of the a-priori step, two corrections applied together:

* a time-dependent amplitude table (`<code>.autolevel`, `G Jones`): per antenna, subband, hand and `solint`,
  `sqrt(r / r_ref)`, with `r` the median of the inner channels of the autocorrelation over its subband mean and
  `r_ref` its interference-free level (a high percentile over the run). It is measured on every scan of every
  source, so a target scan is corrected by its own autocorrelations, not interpolated between calibrator scans;
* the Tsys of each subband is replaced by its own level times the time behaviour common to the antenna's
  subbands (`despike_tsys`): an excursion of one subband alone - on RM015 WB's subband 1 went 19-653 K while its
  correlated signal did not change - is dropped. Its in-band interference share is what the table measures, so a
  Tsys that did follow its interference is not corrected twice.

On the RM015 phase calibrator (L band) the pair brought the residual subband x time amplitude scatter from 3.7%
to 2.3% (median over antennas), and the worst subbands from 24% to 3.4%. Broadband interference filling a whole
subband evenly is invisible to both and left to the flagging.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `true` | Make the table (and level the Tsys) |
| `despike_tsys` | bool | `true` | Level the Tsys across subbands |
| `solint` | float | `10.0` | Time bin of the table, seconds (never across a scan) |
| `edge_fraction` | float | `0.1` | Fraction of the channels at each subband edge left out of the clean-channel median |
| `percentile` | float | `90.0` | Percentile over the run of each series taken as its interference-free level |
| `min_gain`, `max_gain` | float | `0.3`, `1.2` | Bounds on the amplitude correction |

### `[calibration.tsys_smooth]`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `window` | int | `5` | Running-median window, in solutions, used to de-spike Tsys |

### `[calibration.snr_survey]`

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `minsnr` | float | `0.0` | Keep every solution so weak antennas still appear in the survey |

### `[selfcal]`

Controls `obs.selfcal`. Not implemented for the CASA backend yet — see
[Self-Calibration](api/selfcal.md) and [Status](usage/status.md).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `true` | Enable self-calibration step |
| `selfcal_target` | bool | `false` | Also self-calibrate target sources (in addition to phase calibrators) |
| `phase_rounds` | int | `4` | Number of phase-only self-calibration iterations |
| `ampphase_rounds` | int | `5` | Number of amplitude+phase self-calibration iterations |
| `convergence_threshold` | float | `0.05` | Stop iterating when dynamic range improvement falls below this fraction |
| `model` | string | `"modelfit"` | What the calibrators are self-calibrated against. `"modelfit"`: Gaussians fitted to the visibilities as they are calibrated. `"closure"`: Gaussians fitted with the station gains eliminated (difmapy `closurefit`, from the closure phases and amplitudes), so no station error is in the model; a model that does not describe the closures (reduced chi-squared above 5) is not used, and the calibrators' images start from it when it fits better. Components whose flux is not the same in independent parts of the data are left out. Takes about a minute more per calibrator |
| `targets` | string or bool | `"auto"` | Self-calibration of the targets on themselves. `"auto"`: the targets whose signal-to-noise in one scan exceeds `target_min_snr` on three quarters of the long baselines (beyond half of the longest); `true`: every target; `false`: none. Against a model fitted to their closures, whatever `model` says: phases per scan, then `fast_solints`, then `target_amplitude`. Kept only when the dynamic range rises and the closures fit no worse. The positions stay those of the phase-referenced image, kept as `images/<code>_target_<source>.phaseref.fits` |
| `target_min_snr` | float | `20.0` | That signal-to-noise |
| `target_amplitude` | bool | `true` | One amplitude per antenna and subband after the phases, kept when it beats the phases alone |
| `fast_solints` | list | `["2min", "1min", "30s"]` | Phase solution intervals tried within the scans at the end, on a source whose phases are not transferred (the fringe finders, a target self-calibrated on itself); each is kept when it lowers chi-squared by more than its extra solutions would on noise. `[]`: never |
| `fast_phase_rms` | float | `10.0` | A station whose phase moves by more than this (degrees rms) within a calibrator scan gets a strong warning at the top of the report |
| `model_components` | int | `5` | Most Gaussians of the structured model a calibrator is self-calibrated against at the end of its session; each one past the first is kept only when the data ask for it (see `[imaging].component_sigma`, `component_improvement`) |
| `joint_skip_variable` | bool | `true` | Multi-epoch stage: no joint model for a calibrator that varies between epochs beyond the factors common to all sources (each epoch keeps its own self-calibration); an epoch where one source alone changed shape is left out of its joint model |
| `amplitude.enabled` | bool | `true` | `[selfcal.amplitude]`: after the self-calibration, correct what the calibrators agree on - the static level of each antenna's subbands (all calibrators, model-free subband ratios), their time behaviour, and (targets and check sources only) the calibrators' per-scan amplitude self-cal; each kept only where every phase calibrator departs the same way, by the smallest departure |
| `amplitude.window` | float | `1800` | Time scale of the time behaviour [s]: the smoothing on which the calibrators' correlation is tested, and the longest gap between a calibrator's scans that its interpolation bridges (the values come from its scans, interpolated) |
| `amplitude.min_band_change` / `min_subband_change` / `static_sigma` | float | `0.03` / `0.01` / `2` | Smallest band and subband changes kept; significance of a static subband level |
| `check_refine` | bool or list | `true` | Phase-self-calibrate a check source the phase referencing detects at `check_min_snr` or more, and apply its phases to the targets (its own images stay phase-referenced: the check). A list names the check sources allowed to do so; the others stay pure checks (e.g. a phase calibrator demoted to check source) |
| `check_min_snr` | float | `20.0` | Peak of the check source's phase-referenced robust-0 image over the thermal noise its weights predict, needed for `check_refine` |
| `check_solint` | string | `"30min"` | Solution interval of the check source's phase self-calibration |
| `check_max_separation` | float | `1.0` | Degrees. Each target takes the phases of one check source at most: the nearest, if it is within this and closer to the target than the target's phase calibrator. Phases from further away correct another direction (one 3 deg away cost a target 12% of its flux) |
| `transfer_max_misfit` | float | `0.10` | A fringe finder's amplitude corrections go to every field except the fringe finders self-calibrated before it, unless its model misses its self-calibrated data by more than this fraction of the model's amplitude (`model_misfit` in the session report: the weighted rms of the data-model difference beyond the noise, over that of the model). They then calibrate that finder only. This happens with a source the longest baselines resolve, whose station gains carry the model's error. Compact sources at C band already miss by 7-8% (errors that do not close, which no station gain absorbs), so a lower limit keeps every finder local. 0 always transfers |
| `max_anchor_shift` | float | `0.2` | The held stations (the e-MERLIN antennas set on 3C286) may move the median amplitude correction of the other stations by this much in any subband; beyond it their scale is not trusted, the amplitudes are solved again with nothing held, and the report records `anchor_refused`. 0 turns the guard off |

### `[imaging]`

Controls `obs.clean`. Not implemented for the CASA backend yet — see
[Status](usage/status.md). Final imaging uses Briggs weighting with multiple
robust values.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `weighting` | string | `"briggs"` | Visibility weighting scheme |
| `robust` | list[float] | `[-2, -1, 0, 1, 2]` | Briggs robust values to image at (−2 = uniform, +2 = natural) |
| `pixels_per_beam` | int | `10` | Used to auto-compute cell size from the synthesised beam |
| `method` | string | `"modelfit"` | `"modelfit"`: Gaussians fitted to the visibilities, restored with the residuals; `"clean"` on request |
| `calibrator_method` | string | `""` | Method of the sources the self-calibration solves on (fringe finders, phase-reference sources) and of their joint models; `""` = `method`. `"clean"`: hybrid mapping - windowed CLEAN (windows opened on residual peaks at `component_sigma`, CLEAN to `threshold_sigma`) and phase self-calibration cycles, the Bayesian amplitudes and the time curve solved against that CLEAN model, CLEAN images - while the targets and check sources keep `method` |
| `max_components` | int | `5` | Most Gaussians of a modelfit model; each one past the first is kept only when the residual map peaks at `component_sigma` times its rms and the reduced chi-squared drops by `component_improvement` |
| `component_sigma` | float | `5.0` | Residual significance a further component needs |
| `component_improvement` | float | `0.01` | Fractional reduced chi-squared improvement a further component needs |
| `niter` | int | `4000` | Number of CLEAN deconvolution iterations |
| `threshold_sigma` | float | `3.0` | CLEAN stops when the residual peak is below this many times the residual rms *and* the last batch of components lowered that rms by less than 1% (while it is still falling it is made of the sidelobes of uncleaned flux, not of noise); also when the rms starts to rise, or at `niter` |
| `deconvolver` | string | `"hogbom"` | CLEAN deconvolution algorithm (`hogbom`, `clark`, `multiscale`) |
| `search_fov` | float | `1000.0` | Width (mas) of the dirty map searched for each source before difmapy images or self-calibrates it. `0` disables the search. |
| `search_sigma` | float | `8.0` | A peak in that map counts as the source only above this many rms. |
| `recentre_min_beams` | float | `10.0` | The phase centre is moved onto a detected peak only when it lies further than this many synthesized beams from the centre, i.e. when the regular map could miss it. Applies to targets and calibrators alike. |
| `produce_fits` | bool | `true` | Export CLEAN images as FITS files |
| `produce_png` | bool | `true` | Export CLEAN images as PNG thumbnails |

### `[export]`

Controls `obs.export.per_source`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `split_per_source` | bool | `true` | Write each source to its own MS file, `calibrated_data/<code>_<role>_<source>.ms` (role: `target`, `pcal`, `fringefinder`, `check`) |
| `export_uvfits` | bool | `false` | Also write a UVFITS copy of each split MS (`obs.export.uvfits(source)` writes one on demand). |
| `time_average` | string | `"10s"` | Time averaging interval of the split and UVFITS. Empty = no averaging. |
| `channel_average` | int | `-1` | Channel averaging of calibrators and check sources. `-1` = one channel per subband; `N` = average N channels (a subband with fewer is left as is); `1` = keep all. |
| `target_channel_average` | int | `4` | The same for the target(s). |
| `average_targets` | bool | `true` | `false` splits the target(s) at full time and frequency resolution; calibrators and check sources are always averaged. |

### `[plotting]`

Controls the diagnostic plot sets (`obs.plot.diagnostics`, `obs.plot.final_data`).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `workers` | int or `"auto"` | `"auto"` | Most plots drawn at the same time. `"auto"` is half of the usable CPUs, capped by what the disk holding the work directory sustains (2 on an HDD, 6 on a SATA SSD, 8 on NVMe, 4 if unknown). Each runs in its own worker process and reads its own data from the measurement set, which is where almost all the time goes. Never more than the CPUs, and only as many as fit in memory: before a set starts, the peak memory of every plot is estimated from the metadata (the largest single read of the measurement set) and the number is lowered until the largest plots fit together in `memory_fraction` of the free memory. The log shows the plan, and each plot's measured peak beside its estimate. `1` draws them one after another in the main process. |
| `memory_fraction` | float | `0.7` | Share of the free memory (Linux `MemAvailable`) the plots drawn together may take. |

With the dask-ms backend the plots of a set that read the visibilities (spectra, time series, radplots,
corner plots, subband phases, light curve) do not read them one by one: each is first run up to its read,
which is only noted, then all the noted reads are made in **one parallel pass per data column** over the union
of their rows (each row block read, and calibrated on the fly, once, and handed to every plot that needs its
rows), and the plots are drawn from the results in the main process. The log line `plot set <label>: the reads
of N plot(s) made in 1 pass(es) over R rows in S s` reports it; `workers` and `memory_fraction` then only
apply to the remaining plots (uv coverage, plots of other backends).

## CLI Parameter Mapping

CLI arguments override the corresponding TOML parameters:

| CLI Flag | TOML Equivalent |
| --- | --- |
| `-n` / `--network` | `[global] observatory` |
| `--backend` | `[global] backend` |
| `--refant` | `[global] reference_antenna` |
| `-t` / `--target` | `[sources] targets` |
| `-pcal` / `--phasecal` | `[sources] phase_calibrators` |
| `-ff` / `--fringe-finder` | `[sources] fringe_finders` |
| `--check-source` | `[sources] check_sources` |
| `--pwd` | `[global] pwd` |
| `--no-ionos` | `[calibration] ionos = false` |
| `--obsdate` | `[import] obsdate` (every subcommand) |
| `--username` | `[import] username` (every subcommand) |
| `--password` | `[import] password` (every subcommand; never saved to `.project.json`) |
| `--files` | `[import] files` (every subcommand) |
| `--replace-tsys` | `[import] replace_tsys = true` (every subcommand) |
| `--from-step` | *(run control, no TOML equivalent)* |
| `--to-step` | *(run control, no TOML equivalent)* |
| `--scratch` | *(run control, no TOML equivalent; `--force` is an alias)* |
