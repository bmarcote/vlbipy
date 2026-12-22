# Full pipeline

!!! warning "Partially implemented"

    The calibration chain runs end to end and produces calibrated per-source
    data. Imaging and self-calibration run through difmapy on the dask-ms
    backend; on the CASA backend `run()` stops after the export and logs that
    it skipped imaging.

One command takes a project from raw correlator output to calibrated,
Difmap-ready data:

```bash
vlbipy run -p rsm07 -t 3C395 --phasecal 'J1848+3219' --fringe-finder '3C345'
```

or from Python:

```python
from vlbipy import VLBIObs

obs = VLBIObs("rsm07", network="EVN",
              target="3C395", phasecal="J1848+3219", fringe_finder="3C345")
obs.run()
```

## What it does, in order

| Step | What happens |
|---|---|
| `import_data` | find or download FITS-IDI, `.antab`, `.uvflg`; import to a Multi-MS; read metadata |
| `flag.apriori` | apply the observatory `.uvflg`; flag autocorrelations |
| `a_priori` | `gencal` Tsys + gain curve (+ EOP for VLBA/LBA); de-spike Tsys |
| `plot.diagnostics("data")` | raw data: scan SNR, full-Stokes cross-correlations, spectra, time series, corners, radplot, uv coverage |
| `flag.quack` | trim the slewing time per antenna (`[flagging.quack_antennas]`, `quack_interval`, or measured) |
| `flag.initial` | tfcrop on the calibrators, per baseline, strong outliers only |
| `scan_snr` | short fringe fit per scan: SNR per scan, antenna and polarization |
| `instrumental` | select antennas and scan(s), then SBD → MBD → bandpass → SBD → MBD again |
| `flag.edges` | measure the subband roll-off from the bandpass and flag it |
| `apply` | apply the instrumental chain to every field (deferred on dask-ms, see below) |
| `flag.outliers` | per-baseline robust outlier flagging on calibrated data |
| `second_pass` | re-solve the whole chain on the now-clean data |
| `scalar_bandpass` | one amplitude per antenna and subband, levelling the subbands |
| `apply` | full calibration (deferred on dask-ms) |
| `reweight` | `statwt` from the calibrated scatter; then `flag.outliers` and a third pass |
| `export.per_source` | split per source, export UVFITS |
| `flag.statistics` | flagged fraction per antenna / subband over the recorded data left by the a-priori flags (their share reported apart); goes into the report |
| `selfcal` | difmapy self-calibration of the calibrators, re-split; ends with the final `apply`, which writes CORRECTED_DATA |
| `export.phase_centres` | several phase centres only: the others take the target's flags, weights and calibration, are split and then imaged ([EVN](../observatories/evn.md#several-phase-centres)) |
| `plot.diagnostics("corrected")` | the same plots on the calibrated data, with the final calibration |

On the dask-ms backend every `apply` before the last one is *deferred*: it
writes the calibration flags, but not CORRECTED_DATA. The steps in between
read the corrected data through readers that apply the tables to DATA as they
read it, the way AIPS applies its CL table when a task reads with `DOCAL`.
CORRECTED_DATA is written once, with the final chain, so the Multi-MS can be
inspected by hand at the end of the run. See
[the dask-ms backend](../backends/index.md#deferred-application).

A representative run on a 2.8 h, 14-antenna EVN dataset (8.3 GB) takes about
25 minutes, dominated by the two fringe-fitting passes.

## Resuming

Progress is recorded in `.pipeline_state.json`, so a run resumes rather than
repeating work:

```bash
vlbipy run -p rsm07 ...                        # continue where it stopped
vlbipy run -p rsm07 ... --from-step fringefit  # redo from a step onward
vlbipy run -p rsm07 ... --to-step apply        # stop once a step is done
vlbipy run -p rsm07 ... --scratch              # start over, reset the data
```

`--scratch` also puts the measurement set back to the state of its import, so a
fresh run inherits nothing from a previous attempt:

- the flags return to the import's (the `as_imported` flag version);
- CORRECTED_DATA and MODEL_DATA are removed (no import writes them);
- the weights are computed again by the importer's rule, because the fringe fit and
  the bandpass solve with them before the reweighting.

Existing flags are saved as a restorable flag version first. The parts of a Multi-MS
are reset in parallel.

Without `--scratch`, resuming deliberately *keeps* the flags, weights and corrected
data, because those are the run's own work in progress.

## Campaigns

Give several project codes: each epoch is calibrated, self-calibrated and
imaged in its own directory (`<cwd>/<code>`), and the epochs are then combined:

```python
obs = VLBIObs(["V589A", "V589B", "V589C", "V589D"], config="v589.toml")
obs.run()            # every epoch, then obs.combine()
```

```bash
vlbipy pipeline --config v589.toml -p V589A V589B V589C V589D
vlbipy combine  --config v589.toml -p V589A V589B V589C V589D --scratch # only the multi-epoch stage
```

The combination writes to `<cwd>/combined`:

| Path | Content |
|---|---|
| `selfcal/<name>.<calibrator>.joint.mod` | model of the phase calibrator from all epochs together (+ its images and `.json`) |
| `<code>/selfcal/<code>.<calibrator>.joint*` | per-epoch refinement against that model: the gain table and its report |
| `data/<name>_<role>_<source>.ms` | the calibrated epochs of each source, concatenated |
| `images/<name>_<role>_<source>.robust*.fits` | image of all epochs together (+ PNG preview) |
| `<name>.campaign.json` | fluxes per epoch, accepted steps, image statistics of every epoch before and after |
| `html/index.html` | campaign pages: images of every epoch per source and robust value, the calibrated-data plots side by side, light curves and astrometry (positions per epoch, proper-motion fit), one colour per epoch along time; rebuilt by `vlbipy report` with several projects |

`<name>` is what the project codes have in common (`V589`), `<role>` is `target`, `pcal`, `fringefinder` or
`check`. The sources are
declared once for the campaign; an epoch that did not observe one of them
simply ignores it. `merge()` remains for the in-memory dummy backend only.
