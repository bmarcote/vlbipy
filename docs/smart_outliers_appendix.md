# Appendix: smart outlier flagging — the checks behind the design

This appendix records the tests and measurements that shaped the smart outlier flagger
(`vlbipy flag smart-outliers`, the `precal` / `phasecal` / `target` pipeline passes, and difmapy's
Shift+S selection). It explains *why* the model is built as it is. For *what* it does and how to run
it, see [`flag.smart_outliers`](pipeline.md#flagsmart_outliers-vlbipy-flag-smart-outliers).

- **Code:** the statistics live in difmapy (`difmapy/outliers.py`). The measurement-set side is
  `vlbipy/solvers/smart_outliers.py`, and the pipeline stages are in `FlagNamespace.smart_outliers`.
- **Data:** every real-data number comes from **RSM07**, an EVN experiment at 1.6 GHz: 14 antennas,
  4 subbands of 64 channels, about 0.5 MHz per channel. The sources are the fringe finder **3C345**,
  the phase calibrator **J1848+3219** and the phase-referenced target **3C395**.
- **Binning:** every grid uses 15-s bins and 8 channel blocks of 4 MHz per subband, in the parallel
  hands.
- **Synthetic data:** synthetic grids carry a smooth elevation-like trend, antenna gains and Gaussian
  noise, with faults injected on top.

## 1. The model in brief

Per source, every *series* (one baseline, subband, channel block and parallel hand) should follow one
smooth trend in the complex plane: the source does not change, and the gains change only on hour
timescales (elevation). The model has three parts:

1. **Bin test.** Each time bin is compared with the *other* bins of its scan. The reference takes its
   amplitude from the neighbours' median and its phase from linear interpolation of the neighbours.
2. **Scan test.** Each scan's level is compared with a robust local-linear trend of the source's
   *other* scans, out to ±60 min.
3. **Departure parts.** Each departure `V − M` is split into an amplitude part (the projection on
   `M`) and a phase part (across `M`). Each part is divided by its own robust noise.

A fault is nearly always one antenna's and moves all of its baselines together. The antenna statistic
is the median of each part over the antenna's baselines (the phase part sign-turned, since
`V = g₁ g₂*`), times √(2n/π).

- The antenna with the largest statistic beyond `antenna_sigma` is blamed.
- The flag then grows through the rising and decaying edges of the fault (`edge_sigma`).
- The model is refitted until nothing new turns up.

## 2. Checks behind the model (first implementation)

| What went wrong | How it showed | What was changed |
|---|---|---|
| The cell under test was part of its own reference | Clean synthetic data: **21%** flagged | References and trends leave the cell (bin or scan) under test out |
| The trend's own noise was ignored where it is extrapolated | The first and last scans of a track were over-flagged | Departures are divided by the trend's leverage, √(1 + Σaₖ²) |
| The trend window was too narrow | The robust weights collapsed, so a whole-scan dropout was missed | Window ±`trend_minutes` (60); first bisquare weights from the median of the *other* scans |
| A burst over half a scan moved the scan's level | Whole scans were condemned for a partial fault | Bins are judged first, until a fit finds nothing; only then whole scans, on their own |
| A strong outlier is a term in its neighbours' estimators | Clean bins next to a strong fault were flagged | Two-pass reference: the first pass's outliers are left out of the second, with the scan median as fallback |
| Linear estimators follow a ramp | Slewing ramps at scan starts were hidden | Hybrid reference: amplitude of the neighbours' median, phase of the linear drift |
| A majority vote over baselines | Weak faults seen at 2–3σ per baseline were missed | Median of the signed parts × √(2n/π): about √n more sensitive and robust to one bad partner |
| One threshold for cells and antennas | At an antenna threshold of 3σ, clean data lost **1.4%**, and the fits did not converge | Separate `antenna_sigma` = 5. With about 10⁶ cells per phase calibrator, noise alone seeds about one |
| Bright sources have tiny thermal noise | Calibrated fringe finder: **34%** flagged (DE 66%, HH 52%), from residual calibration structure | Tolerance floors added in quadrature: 5% amplitude (`floor`), 20% for scan levels (`scan_floor`), 10° phase (`phase_floor`). Floors at 10% brought it to 1.8%; the defaults above are what ships |
| Noise-free data (simulations, models) | The noise came out NaN | Zero noise is allowed; the floors alone then set the tolerance |

The medians are compiled in difmapy's core (until December 2026 they were optional numba kernels beside a numpy
version, with identical flags). They are tested in difmapy's `tests/test_outliers.py`.

## 3. Complex values or amplitudes alone on raw data

### 3.1 The question

Visibilities are complex numbers, so testing `V − M` as a complex number uses all the information.
Before any fringe fit, however, raw phases rotate with the uncalibrated rates and delays and wander
with the atmosphere. The first implementation therefore tested raw data (and the targets) on
amplitudes alone, as `|V| − |M|`. The checks below led to the current design: **complex values
everywhere, with separate noise scales for the amplitude and phase parts**.

### 3.2 Uncalibrated rates and delays are not the obstacle

- **Rates.** With `align_phases`, every scan of every series is rotated by its mean bin-to-bin phase
  step: a per-baseline, per-scan fringe-rate fit. The bin reference interpolates the phase linearly
  anyway, so a drift is followed even without that alignment.
  - The step can be measured while it stays below half a turn per bin: |rate| < 1/(2 × 15 s) ≈ 33 mHz
    (2 × 10⁻¹¹ s/s at 1.6 GHz).
  - Within one bin, a 10 mHz rate rotates the phase by 54° and reduces the vector-averaged amplitude
    by about 4%. That loss is the same throughout a scan, so the trend absorbs it.
- **Delays.** Each channel block is its own series, so a delay is just a constant phase per block,
  aligned away per scan.
  - Inside a 4-MHz block, a 50-ns delay decorrelates the amplitude by about 6%, again uniformly within
    a scan.
- **Fast phase faults are already visible as amplitude.** Phase instability faster than a bin (an LO
  losing lock, phase-cal glitches) is averaged inside the bin and shows up as an amplitude loss. The
  amplitude test already sees it.
- **What a phase test adds** is sensitivity between one bin (15 s) and one scan.

### 3.3 What raw phases still do: measured on RSM07

The phase of every aligned raw bin was compared with the mean of its two neighbours, and its robust
scatter (Gaussian MAD) was compared with that of the relative amplitude, expressed in degrees. For
thermal noise the two are equal. Antennas with too little data are left out.

| Antenna | DE | EF | HH | IR | JB | MC | O8 | T6 | WB |
|---|---|---|---|---|---|---|---|---|---|
| Fringe finder: phase / amplitude-equivalent (°) | 5.2 / 1.8 | 2.8 / 1.4 | 5.1 / 3.4 | 4.3 / 3.5 | 3.9 / 2.0 | 3.8 / 2.6 | 98 / 50 | 6.7 / 5.9 | 3.4 / 2.1 |
| Phase calibrator (°) | 12.4 / 11.2 | 3.9 / 2.8 | 18.1 / 16.9 | 16.5 / 15.6 | 9.6 / 9.4 | 13.6 / 13.0 | 71 / 47 | 16.3 / 15.3 | 11.0 / 11.3 |

- **Fringe finder (bright):** the phases scatter 1.5–3× more than thermal noise, by 3–5°. This is the
  atmosphere, and the ionosphere at L band.
- **Phase calibrator (weaker):** thermal noise dominates.
- **O8:** this antenna is noise-dominated per cell.
- **Frequency dependence:** the tropospheric phase grows in proportion to frequency, so at 22 GHz the
  same weather gives several times this jitter. A fixed phase tolerance cannot follow that; a measured
  one can.

### 3.4 First attempt: one noise for both parts

The bin noise was measured on the complex radius and shared by both parts (the `old complex` rows
below, with the 10° floor). It was compared with amplitude-only mode, `A`.

- **Fringe finder: fewer flags.** It flagged 2.46% against A's 3.72%, keeping only 60% of A's flags.
  The phase scatter inflated the shared noise and blunted the amplitude test.
- **Phase calibrator: more flags.** It flagged 2.79% against 1.49%, most of the extra on WB.
  - Those extra WB flags fall in the first bins of the scans with data.
  - They are driven by the **amplitude** part: the median radial part was −1.4 to −2.3, and the
    median signed phase part at most ±0.15.
  - The projection on `M` is unbiased and Gaussian at any signal-to-noise ratio, while `|V| − |M|` is
    biased upwards by noise (Rician). That bias masks small amplitude drops on a weak source.
- **Other variants:** a 30° phase floor changed little (2.42% / 2.30%). Without alignment the result
  was 2.59% / 3.26%: the bin reference already follows the drift, and alignment matters mostly for
  comparing scans.

Synthetic check: 10 antennas, signal-to-noise ratio 20 per cell, per-scan random rates and phases, and
antenna phases random-walking by 4° per bin. Three faults were injected over 4 bins:

- antenna 3 jumps by +60° in phase;
- antenna 6 drops by 20% in amplitude;
- interference with a random phase, at 30% of the signal, is added on antenna 8's baselines.

| Test | Phase jump found | Amplitude drop found | Interference found | Other cells flagged |
|---|---|---|---|---|
| A: amplitudes only (`\|V\| − \|M\|`) | 0% | 100% | 73% | 0.49% |
| B: complex, one shared noise | 100% | **25%** | 94% | 0.53% |
| E: complex, separate noises | 100% | 100% | 100% | 0.89% |

"Other cells" includes the edges grown around the injected faults. E most likely grows more of them
because it finds more of the faults: on clean data it flags almost nothing (§3.5).

### 3.5 The fix: each part its own noise

The amplitude part (the projection) and the phase part (across) each get their own robust noise: the
Gaussian MAD per scan, followed over the ±60-min window. The scan-to-scan test likewise gets a
separate spread for each part.

- Atmospheric scatter now widens only the phase tolerance.
- The amplitude test keeps its sensitivity, and stays unbiased at low SNR.
- In amplitude-only mode (`use_phases = False`) nothing changed: its flags are bit-identical to before
  on every RSM07 grid.

**False alarms on clean synthetic data** (10 antennas, no faults):

| Signal-to-noise per cell, bins per scan, phase wander | A | B | E |
|---|---|---|---|
| 4, 7 bins, 1°/bin | 0.13% | 0.02% | 0.04% |
| 4, 7 bins, 4°/bin | 0.22% | 0.03% | 0.04% |
| 50, 10 bins, 1° or 4°/bin | 0.00% | 0.00% | 0.00% |

At low SNR the complex tests raise fewer false alarms than `|V| − |M|`, whose noise is skewed.

### 3.6 RSM07 with the final code

Amplitude-only flags are identical before and after the change, so they appear once.

| Data | Amplitude only | Old complex (shared noise) | **New complex** | Share of amplitude-only flags kept | Added (of all data) | Second pass finds |
|---|---|---|---|---|---|---|
| Fringe finder, raw (`precal`) | 3.72% | 2.46% | **4.13%** | 92% | 0.72% | 0.000% |
| Phase calibrator, raw (`precal`) | 1.49% | 2.79% | **3.83%** | 59% | 2.94% | 0.009% |
| Phase calibrator, calibrated (`phasecal`) | 1.68% | 2.91% | **4.80%** | 76% | 3.52% | 0.053% |
| Fringe finder, calibrated | 5.31% | 3.19% | 3.33% | 62% | 0.01% | 0.002% |
| Target, calibrated (`target`) | 13.59% | 14.14% | 14.36% | 84% | 2.88% | 0.247% |

"Second pass finds" is what a new pass flags after the new complex flags are applied: the model has
converged.

**Where the extra flags are** (new complex minus amplitude-only):

- **Phase calibrator, raw:** 2.94% added. A third of it is in the first two bins of the scans; by
  antenna, WB 11.3% of its data and the others at most 2.1%.
  - In the first fit, the median amplitude part of these cells is 1.42 and the median phase part 0.47.
    The phase part is the larger in only 23% of them.
  - So they are amplitude effects, found because the projection is unbiased.
- **Phase calibrator, calibrated:** 3.52% added. WB is 12.1%, and JB, IR, MC and T6 2.4% each;
  amplitude-driven, with the phase part the larger in 17% of the cells.
  - **WB is real.** By position in the scan, the share of WB's cells flagged in bins 0–6 is
    0.00 / 0.38 / 0.47 / 0.14 / 0.02 / 0.01 / 0.01, against 0.00 / 0.25 / 0.30 / 0.09 / … with
    the old complex test.
  - Across the 31 scans, WB's band-averaged amplitude relative to the scan median has these
    10/25/50/75/90% quantiles:
    - in bin 1: 0.05 / 0.06 / 0.98 / 1.00 / 1.01;
    - in bin 2: 0.57 / 0.59 / 0.98 / 1.00 / 1.01.
  - So in about 30% of the scans WB is still slewing onto the source: 5% of its amplitude in bin 1,
    57% in bin 2. The other baselines' median stays within 0.1% of 1 in every bin.
  - The 2.4% on JB, IR, MC and T6 was not inspected.
- **Target:** 2.88% added and 2.11% dropped.
  - Added: HH 5.4%, T6 4.4%, MC 4.2%. Dropped: WB 4.2%, EF 2.5%, HH 2.3%.
  - The added cells are split evenly between the amplitude and the phase part: the phase part is the
    larger in 49% of them.
  - A second pass still finds 0.25%, and the fits reach the 10-iteration cap.

**Why the calibrated fringe finder flags fewer cells in complex mode.** The thresholds of a 2-D test
are radii with the same tail probability as the 1-D sigmas (`sigma_radius`):

- `sigma` = 3 → 3.44, `antenna_sigma` = 5 → 5.36, `edge_sigma` = 1.5 → 2.01.
- A fault seen only in amplitude therefore grows fewer edge cells.
- Verified: with the complex thresholds set to the 1-D radii, the calibrated fringe finder flags 5.65%
  and keeps 91% of the amplitude-only flags.
- So this is a stricter false-alarm convention, not lost sensitivity, and it was kept.

### 3.7 Conclusions and defaults

- **Raw calibrators (`precal`): complex values**, phases aligned per scan. This catches phase-only
  faults and interference that amplitudes alone miss, and is unbiased at low SNR.
- **Phase-reference sources after mbd2 (`phasecal`): complex values**, as before, now with separate
  noises.
- **Targets (`target`): amplitudes only by default** (`[flagging.smart].target_phases = false`). On
  RSM07 the complex test only moved flags between antennas. Half of its additions are phase-driven on
  a phase-referenced source, and it converged less well. Turn it on per experiment where the target is
  phase self-calibrated.
- **`use_phases = False`** (`vlbipy flag smart-outliers --no-phases`) stays for data whose phases
  cannot be followed even within a scan.
- **difmapy Shift+S** keeps its rule: a box drawn on a phase panel tests the complex values, and one on
  an amplitude panel tests amplitudes only.

## 4. Which flagging steps it replaces, and when each runs

| Step | With the smart flagger (dask-ms) | Why |
|---|---|---|
| A-priori flags, autocorrelations | Kept | Known-bad data and structural flags |
| Quack | Kept | The targets are too faint for the smart flagger to see their slews |
| Weak polarizations | Kept | A whole-receptor decision from the fringe-SNR survey |
| Band edges | Kept | Systematic per-channel roll-off, not outliers |
| Off-source | Kept, runs before `phasecal` | Transfers slew times to the faint fields |
| tfcrop (`flag.initial`) | Replaced by `precal` | Raw fringe finders and phase calibrators, before any solve |
| Per-baseline pass of `flag.outliers` | Replaced by `phasecal` | Phase-reference sources (or the targets without phase referencing) after mbd2; again after reweighting |
| — | `target` (new) | Targets and check sources with their final calibration, before the split |

## 5. Performance

- **Phase calibrator (481,200 rows):** reading the raw data takes 5.6 s cold (0.2 s with the files
  cached). Modelling 362k cells takes 1.6 s.
- **Fringe finder:** the model takes 0.2 s.
- **First call:** about 2 s more, to compile the numba kernels.
- **Applying flags:** 491 flag commands are applied natively in 0.9 s.
- **Large grids:** a 24-million-cell synthetic grid is modelled in 9–14 s.
- **Cost of the change:** the separate noises cost one more median per fit.
  - Raw phase calibrator: 1.5 s with the shared noise, 1.6 s with separate noises.
  - Target: 2.1 s against 2.7 s, which also needed one more fit.

## 6. Limits and open questions

- **Tuning:** the defaults were tuned on one L-band experiment.
- **Changing weather:** at high frequency, weather that changes within an hour could still be flagged
  as phase faults, because the phase noise is followed over ±60 min.
- **Not inspected:**
  - the 0.7% the complex test adds on the raw fringe finder (mostly HH);
  - the 2.4% per antenna on JB, IR, MC and T6 on the calibrated phase calibrator;
  - which of the two target flag sets is closer to the truth.
- **End-to-end runs:** the whole pipeline has not been run end to end with these defaults. Each pass
  and the CLI were checked on their own.
- **PC → target extension:** the extension of a lost phase-calibrator scan to the target scans next to
  it is tested on synthetic data only.

## 7. Closure invariants instead of, or on top of, amplitudes and phases

The closure invariants (closure phases and closure amplitudes as complex numbers) do not change with any
antenna gain. Two ways of using them were tested, on raw and calibrated grids of RSM07, ES123A and ES116A
(8 sources and stages), with faults injected into the real data. Their information was taken with Gaussian
noise: the antenna gains are solved in every cell and what is left on each baseline is tested
(`difmapy/closing.py`).

| Injected fault, share of its cells found | Today | Closures alone | Today + closures (`closures = true`) |
|---|---|---|---|
| Antenna phase jump, 60° (bright grids) | 79–100% | 23–57% | as today |
| Antenna amplitude drop, 20% (bright grids) | 71–100% | 1–19% | as today |
| Antenna slewing onto the source (bright grids) | 84–100% | 0–3% | as today |
| Interference on all baselines of an antenna | 48–99% | 68–100% | 63–100% |
| Interference in one channel block of an antenna | 27–97% | 52–100% | 42–100% |
| One baseline, 30% error | 6–16% | 44–98% | 57–99% |

- **Not instead.** A drop, a jump or slewing of an antenna closes: the invariants do not change. Those are the
  faults that matter most here.
- **On top, yes.** Nothing found today is lost, and errors of a single baseline are found 4 to 11 times more
  often. The wander of the two antennas, which hides them in time, is gone from what is tested.
- **No new false alarms.** Clean synthetic data gain at most 0.006%; the real grids 0.01–0.04%. A first version lost up
  to 2% of faint clean data (signal-to-noise about 1 per cell): antennas whose gain is not measured to 15 sigma in a cell
  are not tested, so faint sources gain nothing from it.
- **These data have very few such errors.** Of the cells it adds on the real grids, the other hand, not used, shows
  an outlier in 0–9% (chance: 1–3%). It is an insurance against interference and correlator faults, not a cure for
  RSM07.
- **Cost:** half as long again as the antenna test (7 s for 362,000 cells).

**A weakness of the antenna test it brought up.** The statistic takes the baselines of an antenna as independent, but its
own phase wander is common to all of them. On clean synthetic data with phases that wander by 4° per 15-s bin
nothing is flagged; at 10° per bin, 6–16% of the good data are, at 20° nearly half. Measuring each antenna's own
scatter halves that without losing faults, but does not remove it. Not changed yet.

## 8. Reproducing

The grids come from `build_grid` in `vlbipy.solvers.smart_outliers` and are compared with
`difmapy.outliers.find_outliers`:

```python
from difmapy.outliers import OutlierSettings, find_outliers
from vlbipy.solvers import smart_outliers as so
from vlbipy.solvers.msio import read_layout, read_setup, table_engine

ms = "rsm07.mms"
engine = table_engine()
setup, layout = read_setup(ms, engine=engine), read_layout(ms, engine=engine)
corrs = [i for i, label in enumerate(so.correlation_labels(ms, engine)) if label in so.PARALLEL]
field = setup["field_names"].index("J1848+3219")
scans = [s for s in so.scan_table(layout) if s["field"] == field]
grid = so.build_grid(ms, layout=layout, setup=setup, field=field, scans=scans, column="data", corrs=corrs,
                     timebin=15.0, blocks=8, engine=engine)["grid"]
for phases in (False, True):
    result = find_outliers(grid, OutlierSettings(align_phases=True, use_phases=phases))
    print(phases, result.summary(grid)["fraction"])
```

`so.smart_outliers(ms, fields=[...], column="data")` runs the whole pass, reading and commands
included, and writes nothing. The synthetic cases are in difmapy's `tests/test_outliers.py`:

- `test_wandering_raw_phases_neither_flag_clean_data_nor_hide_an_amplitude_drop` fails with the shared
  noise;
- `test_a_phase_excursion_of_raw_data_is_found_through_the_wander`.
