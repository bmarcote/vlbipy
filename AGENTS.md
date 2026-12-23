# vlbipy development notes

## Build & test

- Editable install in `/home/marcote/.venv` (`uv pip install -e .`); `difmapy` is the sibling checkout,
  a required dependency since 0.7.0. It is not on PyPI: installs, and the docs workflow, get it from GitHub first. Not as an
  address in `pyproject.toml`: that would replace the editable checkout at every install.
- `python -m pytest tests -q`. The AI mode has its own synthetic-data tests in `tests/test_ai.py`. On the macOS machine use
  `~/.venvs/venv313/bin/python` (the repo's `venv/` has a casacore built against a missing Homebrew library).
- Tests never reach the network: `tests/conftest.py` makes `tools.download_file`/`fetch_url_text` fail for http(s).
- `vlbipy -p EB104G ...` uses `./EB104G` as its work dir. Raw files (FITS-IDI, `.antab`, `.uvflg`) are looked
  for in the work dir, its `input_data/` and its parent (`fitsidi.search_dirs`, nearest first), so files
  downloaded by hand into the directory where vlbipy is started are found; the converted `.flag` and all
  products go into the work dir.

## AI mode (`src/vlbipy/ai`)

Data-driven diagnostics and decisions; user documentation in `docs/usage/ai.md`.

| module | role |
|---|---|
| `visstats` | the statistics cube: per (field, scan, baseline, spw, hand, time bin) vector/scalar averages, power, noise; reads any column or **any partial calibration chain on the fly** (`chain=`), or the flags of a saved flag version (`flag_version=`) |
| `antenna` | robust antenna-based decomposition of baseline log-amplitudes: gains vs time, subband offsets, hand ratios |
| `tsys` | Tsys assessment, checks against the raw amplitudes, the repair plan and `repair_table` |
| `distributions` | Rice / von Mises tests of calibrated data and the `flagdata` commands they imply |
| `knowledge` | the expert rules, each with its evidence (`vlbipy ai rules`) |
| `features` / `model` | labelled feature rows, review files, the numpy decision forest (`data/ai/model.json`) |
| `namespace` | `obs.ai`: `prediagnose`, `repair_tsys`, `flag_distribution`, `postdiagnose` |

Invariants worth keeping:

- **Noise comes from time differences, never from channel differences.** SFXC channels have adjacent-channel
  noise correlation 0.50 (windowed FFT); channel differences underestimate the variance ~3x, and the variance of a
  channel average is `sigma^2 (1 + 2 rho1) / n`. `visstats` measures `rho1` per hand and stores `noise2_avg`;
  every SNR/z-score must use it. The phase-independent amplitude `sqrt(power - noise2)` is only as good as
  `noise2` - with the channel estimator it invented a "decorrelation" of T6 on EB104G.
- The pre-diagnostic reads the raw data with the **a-priori flags only** (flag version `ai_apriori`, saved right
  after `flag.apriori`, reused afterwards - never re-saved from a later FLAG).
- Raw-data amplitude tests are only meaningful against the Tsys: a raw drop the Tsys follows is calibrated away.
  `tsys.check_trend_against_raw` returns the slow and the scan-to-scan slope of raw log-amplitude against
  `-0.5 log Tsys`: ~1 real, ~0 measurement noise, >1.2 with high correlation absorption the ground Tsys misses.
- Distribution tests compare each baseline with **its own** behaviour (running complex median along time, model
  noise, a fitted fractional jitter); "bad" must be bad in absolute terms at high SNR (scan jitter > 20%, bins
  departing > 10%), or a 2-degree atmospheric wobble at SNR 100 flags a third of the best baselines.
- Never write into another experiment's directory to collect training data: use the read-only path
  (`visstats.visibility_stats` + `tsys.read_syscal` + `AINamespace._diagnose_raw/_assess_tsys` on a stub
  observation whose `work_dir` is elsewhere).

Adding an experiment to the training set: run `vlbipy ai -p CODE` (or the read-only path), review the rows in
`<work_dir>/ai/CODE.features.jsonl`, write a review file like `data/ai/EB104G.review.json` for the labels that are
wrong, copy the reviewed rows to `data/ai/CODE.features.jsonl` and run `vlbipy ai train -p any`.

## Agent skills (`src/vlbipy/agent/`)

- `agent/skills/<name>/SKILL.md` (+ `references/`) are the VLBI skills shipped as package data: `reduce-vlbi-data`
  (science, S0-S21), `reduce-vlbi-vlbipy`, `reduce-vlbi-casa`, `reduce-vlbi-aips`. `vlbipy skills list|show|path|install`
  (`agent_skills.py`) installs them for agents; `agent/` is also a Devin/Claude plugin (`.devin-plugin`,
  `.claude-plugin`; root `.claude-plugin/marketplace.json`). The plugin root is `agent/`, not the repo root, because a
  Devin plugin injects the `AGENTS.md` at its root into every session.
- **Every calibration lesson added below must also go, condensed and anonymised (no experiment codes or target
  names), into the skills** - usually `reduce-vlbi-data/references/*.md`, and `reduce-vlbi-vlbipy` when a step,
  option or default changes. `tests/test_agent_skills.py` checks the skills against the CLI, `STEP_ORDER` and
  `defaults.toml`, and rejects project codes and local paths.

## EVN a-priori tables (2026-11-10)

- EVN FITS-IDI carry Tsys/GC tables since January 2023, but the appending had issues: `EVNObservatory.prepare_for_import`
  replaces them with the archive `.antab` (fetched from `pipe/` when missing); `[import].use_embedded_tsys = true`
  keeps them. The flag-only call after the import (`_ensure_flag_file`) passes `tsys=False` and never rewrites them.
- dask-ms (2026-12-19): the FITS-IDI files are not modified. `handler.antab_to_load` says which `.antab` to use and
  `solvers/antab.load_antab` writes SYSCAL and GAIN_CURVE of the (Multi-)MS in place, after the import or, when they
  are missing, at the a-priori step. `FT` multiplies Tsys (checked against the raw text on three experiments).
- CASA backend (fixed 2026-12-20, one set per pass): `append_tsys` replaced the table of the first file only. An
  experiment correlated in several jobs (ES116A, `_1_1` to `_4_1`) has embedded tables in the first file of each,
  without `FT`, and importfitsidi concatenated them: four contradictory Tsys per time, off by `1/FT` (UR 5.5) in three.

## Several phase centres (ES116A, 2026-12-20) (solvers/phase_centres.py)

- User's rules: data are never duplicated; every extra phase centre goes to its own MS/MMS; whatever calibrates the
  target is applied to them in the same way before imaging; the primary-beam correction comes later, from a script of
  theirs (one more table per phase centre, appended to the chain `follow_reference` records).
- ES116A has four passes (`_1_1` to `_4_1`): 2 668 770 UV_DATA rows, of which 782 055 are the calibrators repeated,
  bit-identical. G2 stays in `es116a.mms`; G2A, J1029A and J1029B (within 25 arcsec, simultaneous) get a set each.
  Before, the calibrators counted up to 4 times and J1029B was taken for a phase calibrator of J1029A.
- Each pass also carries the whole SYSCAL / GAIN_CURVE: only the rows of the passes a set uses, once per antenna,
  subband and time. One pass: the import is unchanged, byte for byte (RSM07).
- CASA backend (user's rule): one set per EVN pass (`exp_n_1.IDI*`), calibrators included; the same calibrator data may
  be in different sets, never twice in one. `separate_passes` groups the files by observing time (consecutive passes stay
  together; other arrays also need the same frequencies), `describe_sets` finds the references, `CasaExportOps.phase_centre`
  runs `applycal` and copies flags and weights. The passes are imported in parallel (`write_set_job`, a worker process
  each: CASA is not thread-safe) if the disk has room for every `partition` at once. `.<code>.importing` lists the sets
  while that runs; `is_imported` is false with it, and the next import deletes them (a plain MS has `table.dat` at once). `initweights` refuses a whole Multi-MS: run it on each part.
  `append_tsys` / `append_gc` now run per pass: before, the passes after the first kept embedded tables without `FT`.
- casatasks on a whole Multi-MS loops over its parts and only logs the errors (`ParallelTaskHelper`): `applycal` failed on
  all of them and the data went on uncalibrated. Apply through `run_applycal`, which raises. `applycal` with a gain-curve
  table also needs the `GAIN_CURVE` subtable in the measurement set (it comes from the first FITS-IDI file of the pass).
- `<code>.mms` is written last: its root `table.dat` is what marks an import as complete.
- Run checked (2026-12-20): splits of the three phase centres have the target's flags (identical), weights (2e-5) and
  tables; 39 min, no CASA. J1029B, once a "phase calibrator" at S/N 83, was noise self-calibrated on 1% of its data (3
  antennas); with the target's calibration no scan reaches 5 sigma. Doubt any S/N that rests on so little data.
- The archive's new `es116a.antab` has real Tsys for ME (a-priori scale right to 1%; before, a placeholder) but `FT = 1`
  for every station: UR then needs x2.4 and T6 x1.3 from the self-calibration, as their old `FT` (5.49, 1.885) says.
- FIELD keeps every source in every set (same field ids, so the recorded chains can be shared); `metadata` lists
  only those with rows, which is what keeps the phase centres out of the calibration.

## Gain curves longer than 8 coefficients (2026-12-04)

- CASA's `gencal gc` table (EPowerCurve) holds 8 coefficients per polarization and drops the rest silently; some
  `.antab` polynomials have 9 (JB), and the cut-off is wrong by x20 at 60 deg. The import keeps every term
  (`NUM_POLY` = len(POLY)).
- dask-ms writes the table natively (`solvers/gaincurve.gaincurve(max_coefficients=None)`, hooked in
  `DaskMsCalibrationOps._run_gain_curve_task`): `FPARAM` of `2 x max(8, longest)`; tables with no long polynomial
  stay bit-identical to CASA's. A long one is re-expanded el -> za and scaled in float64 and rounded to float32 once
  (CASA's float32 matrix loses ~1% at nine terms). It reads `caltables/<code>.gain_curve.original` when a CASA run
  already refitted the MS; a request the native writer refuses falls back to the CASA path, refit included.
- CASA backend (`_fit_gain_curves_to_casa`): the refit is now a `POWER(ZA)` polynomial (gencal copies it, no float32
  re-expansion: 3-50 deg went 0.07% -> 0.8% that way), its error measured on float32 coefficients rounded from the
  highest degree down with the lower ones refitted (plain rounding cost 2.5e-3 in zenith angle), and a warning when no
  8-term fit reaches the tolerance (horizon to zenith: 370%; the 8-88 deg default range: 2%).

## Campaign threads and CASA (2026-12-13)

- The projects of a campaign calibrate in threads of one process (`VLBIObs._calibrate_projects`), and casatasks /
  casatools are not thread-safe. Every casatasks call now holds `casa.CASA_LOCK` (an RLock; `SerialTasks` wraps
  `CasaBackend.tasks`, `dask_ms._CASA_LOCK` is the same lock). A `--scratch` campaign ran three `clearcal`s at once and
  one failed in CASA's table layer (`RegularFile::move error ... table.dat_tmp`, GG087B), and the reset went on with
  the previous run's flags and weights.
- `NativeFlagTasks.clearcal` runs `solvers/clearcal.clearcal` (worker processes per part) for a whole-MS call; a
  selection, or an MS holding a virtual model (`has_virtual_model`: CASA's clearcal also clears those records), still
  goes to CASA. Its MODEL_DATA is CASA's unpolarized 1 Jy point (1 in the parallel hands, 0 in the cross hands: it had
  written 1 in all four), checked identical to CASA on a GG088 subset.
- The `--scratch` reset (`CasaDataOps.reset_calibration`) no longer runs clearcal or the casatools `_reset_weights`:
  `solvers/reset.reset_to_import` removes CORRECTED_DATA and MODEL_DATA from every part (no import writes them;
  rewriting them took 69 min for GG088's 250 GB) and rebuilds the weights by the importer's rule
  (`IMPORT_WRITES_SPECTRA`: the native importer's WEIGHT_SPECTRUM/SIGMA_SPECTRUM with x1 autocorrelations and
  WEIGHT = 1/median(SIGMA_SPECTRUM)^2, checked against `idi_import.convert_block`; CASA's importfitsidi: WEIGHT only),
  weight 0 where the restored `as_imported` flags flag. `_reset_weights` had opened the Multi-MS as one table: a
  ConcatTable cannot remove columns (SEVERE), so the previous run's statwt WEIGHT_SPECTRUM stayed. CASA's own
  `initweights` fails on a Multi-MS the same way. No run before 2026-12-13 ever reset the weights: they resumed on the
  previous statwt/applycal weights, which the fringe fit and bandpass (before `reweight`) solved with. The correlator's
  per-sample weight and VIS_SCAL are not in the MS; the reset takes both as 1 (the FITS-IDI of GG087A/B and GG088 are
  deleted, so their import weights cannot be compared).
- A failed `--scratch` reset now stops that project (`BackendError` from `_reset_existing_data`) instead of an
  anomaly: going on calibrates on the previous attempt's flags and weights, which `--scratch` exists to prevent.
- Fringe finders' amplitude tables (`SelfcalNamespace._apply_to`, `calibrator`): a finder's `selfamp_` goes to every
  field but the finders before it in `obs.sources.fringe_finders` (the solve order), and stays on the finder when
  the session's `model_misfit` (`difmap.model_misfit`: sqrt((chisq - ndata) / sum w|M|^2) after the time-amplitude
  step) exceeds `[selfcal].transfer_max_misfit` (0.10; it was 0.05, but compact C-band
  finders and the phase calibrator itself miss by 7-8%, so every finder stayed local). Before, every finder's table went everywhere and the calibrators
  split for their sessions took the later tables in place: GG088's 3C286 (resolved by the VLBA, misfit ~9%, station
  corrections HN 1.62, YY 1.54, NL 1.28, BR 0.80) put J1905+1943's final image at 190 mJy against 128 from its own
  session, and J1923+2010's at 60 against 41; the phase calibrator's gains (HN 0.64, YY 0.66, NL 0.79, BR 1.25) undid
  it for the target. Measured on run19 splits after per-scan amplitude self-cal: compact finders and phase
  calibrators 0-2.5%, GG088 3C286 8.6%, GG087B J1925_FF 16%, J1925+211 41%.

## Relayed fringe solutions (ES123A, 2026-12-18)

- `[calibration.sbd|mbd].relay_km` / `relay_candidates` (`relays.py`, `CasaCalibrationOps._solve_relays`,
  `_relay_sbd`): an antenna weak or unsolved on a source from the main reference is fringe-fitted against a solved
  neighbour within `relay_km` (`antenna='X,R&'`, `refant=R`), and (X - ref) = (X - R) + (R - ref) goes into the main
  table (`relays.compose`; `vlbipy.relays.json` next to the table records who went through whom).
- ES123A (18 cm), J1832-2039: HH solved from EF on 3-13 of 27 scans (noise), through ME (812 km) on 27/27 at SNR
  3000-10000 with 0.0-0.06 ns delay steps; HH kept 28 % of its J1832 data and 9 % on the target (0 % without).
- The model pass broke it: the fit against the J1832 model "solved" HH from EF at SNR >= 3 on 15/27 scans (delays to
  -27 ns, steps 3.2 ns < the 7.8-ns limit), so the retry adopted them and the relay was not tried. Applied, they took
  HH-ME on J1832 from vector/scalar 0.98 (0.43 Jy, before the fringe tables) to 0.08; self-calibration then fitted
  ME x1.06 against 1.7-1.8 on 3C454.3 and the J1832 image fell from peak/rms 568 to 217 (HH flagged at imaging: 219).
  Every weak pair now goes to the relay, adopted ones too, and a relayed cell replaces a direct one where the relay
  fringe is `RELAY_REPLACE_SNR_RATIO` (5) times stronger (`compose(replace_ratio=)`).
- Whether the relay is tried must not hang on one noise peak: peaks of the two hands, all at SNR 4.4-6.0, once "solved"
  HH on 14 of 27 scans (13 the run before; the limit is `retry_below` = half), the relay was skipped and the target kept
  4 % of HH instead of 64 %. What tipped it was one more Tsys row (JB, 0.3 % in a gain). An antenna whose delays jump by
  more than `max_delay_step` is now treated as not detected, however many scans pass the SNR limit.
- Diagnose a relay by applying the chain up to the fringe tables to the X-R baseline (`solvers.apply.apply_tables`
  with the frozen tables of `.vlbipy_corrected/record.json`): it must stay coherent.

## Judging calibrator models by model division (2026-12-18)

`modeldiv.py` (metrics). The study itself (`modelstudy.py`: candidates, cross-validation, synthetic truth;
`python -m vlbipy.modelstudy SPLIT.ms --out DIR`) was removed on 2026-12-21 once answered: it is in git at cc22b11. Tested on ES116A (1013+2449, 4C39.25), ES123A (3C286, 3C454.3, J1832-2039): real splits plus 25
synthetic cases per seed (each split's coverage, weights and noise with a known structure: its own CLEAN or Gaussian
model, gains, random or static non-closing errors), where the damage a model does is known (`induced_errors`: the
amplitude, flux-scale and phase errors a self-cal against it hands on).

- Self-cal of V against M and point-source self-cal of R = V/M (weights w|M|^2) are the same solve: same gains, same
  chi-squared. "How point-like V/M is after self-cal", read as a chi-squared, is `model_misfit` again. What division
  adds: closure phases/amplitudes of R (gain-free), the residual Gaussian in |R| fitted with per-scan antenna gains,
  and the dirty image of R after self-cal.
- Choosing among candidates (point, 1 Gaussian, up to 5 Gaussians, phase-only hybrid CLEAN, the last two refined by
  division) does not beat always taking the Gaussians (the pipeline's choice) reliably. Over 100 synthetic cases
  (four noise/gain seeds; damage = induced amplitude rms + flux-scale error, 9.6% on average for the Gaussians, 7.6%
  for the best candidate): picking by the largest off-peak residual of the V/M image (beam scaled to the peak removed)
  9.2%, better in 47 cases and worse in 35 (sign test p = 0.2), per-seed means -1.5 to +0.9 points; by self-cal
  misfit, in-sample or held-out closure-amplitude chi-squared within +-0.3 points of the Gaussians. Every metric ranks
  the candidates with a median Spearman of only 0.62-0.66 against the damage; the off-peak residual has the smallest
  regret (mean 1.7%, worst 8.7%). The first two seeds (50 cases) had looked better (27 vs 12): check rankings like
  these on more than one noise realisation.
- Held-out scans (cross-validated closure amplitudes) guard against overfitting with many scans, but with 2-3 scans
  (leave one out) they prefer a point source: 4C39.25 (3 scans) would get a point that hands on 30% amplitude errors.
- Real data carry 2-5% non-closing amplitude errors on some baselines (ES116A: UR -5..+5%, short e-MERLIN ones -1..-2%;
  ME 0.3-0.5%). Closure chi-squared of the best model stays 5-25 at calibrator SNR, and the residual Gaussian reads
  -0.6 mas on 1013+2449 for every model (CLEAN too; -0.07 on synthetic data of the same structure). A model cannot be
  certified by an absolute point-likeness; only candidates ranked against each other.
- Correcting a model by the residual Gaussian (convolve, `refine_by_division`, kept only when the closure amplitudes
  improve) makes things worse more often than better: 20 better / 38 worse of 100 for the Gaussians, 21 / 41 for
  CLEAN. Its one clear real success: 3C454.3's 2-component fit 2.3 mas too compact (closure-amplitude chi-squared
  577 -> 61, held out 704 -> 243) - amplitude self-cal against a too compact model makes the data agree with it;
  closures do not.
- Failures the gain-free tests catch: 4C39.25's 5-Gaussian fit put 0.21 Jy at 86 mas (3 scans): its closure phases fit
  worse than a point (chi-squared 170 vs 23). 3C286 at 18 cm: phase-only hybrid mapping CLEANs 10.6 of ~12.8 Jy; the
  missing flux goes into the gains (synthetic: flux scale x1.14-1.20).
- Per-sample amplitudes cut at an SNR read noise as structure (Rice bias + selection: -0.6 mas); `residual_size` fits
  debiased powers per window. Synthetic data need realistic residual phases (~30 deg per scan): uniform random phases
  left the first map incoherent and self-cal settled 180 mas off. Align models before comparing them to a truth
  (several cross-correlation peaks: sparse coverage has sidelobes within a few per cent).
- Weak sources (~10-20 mJy, J1029B) give no closure statistics: the tests need SNR >~ 3-5 per scan on most baselines.

## Calibration lessons (EB104G, 2026-10-30)

- The scalar bandpass levels the two hands together (`level_hands`): nothing downstream can correct an RCP/LCP
  offset (difmap gains are per station).
- Bayesian gscale per station and subband (`[selfcal].bayes_per_if = true`): one level per station, each subband
  around it shrunk by `bayes_if_sigma` = 0.1 (weak stations' per-IF noise collapses; EM178's 5-15% subband steps on
  the fringe finders, left by a scalar bandpass the weak phase calibrator could not solve, are levelled); a time-dependent, median-normalised amplitude
  self-cal per scan follows what the Tsys cannot (`[selfcal].time_amplitude`). A fringe finder's time curve
  applies to itself only.
- The time-dependent amplitude solve uses `float_scale=True`: difmap's default holds the mean gain of each IF at
  one, and one station that needs a large correction (T6) drags all the others (chi-squared x60 on EB104G).
  Corrections more than x5 from a station's median are written flagged (no signal), not applied.
- The time-dependent curve corrects the calibrator it was solved on; transfer to targets is opt-in
  (`[selfcal].time_amplitude_transfer`): on EB104G it made the check source worse (reduced chi-squared 28.9 ->
  34.9, image SNR 204 -> 180) because a per-scan solve against the calibrator's model carries its structure.
- A constant Tsys with DPFU = 1 (JB, T6) is an SEFD: the a-priori calibration then carries no time dependence.
- `mbd_smooth` (delay/rate smoothing) was suspected of decorrelating the calibrators and cleared: identical
  coherence with and without it.

## Calibration lessons (EM178 / RSM06B, 18 cm near the Galactic plane, 2026-11-07)

- Self-calibration order: each fringe finder (on data carrying the earlier ones' amplitudes; one that cannot be
  self-calibrated is skipped), its amplitude table to every field and its phase and time curve to itself only;
  then the phase-reference source (the target with inverse phase referencing), whose phase x amplitude table
  goes to itself and the fields it calibrates. The corrections multiply: the dashboard's "Total" tab is
  scalar bandpass x every self-cal amplitude table applied to the target fields.
- A scatter-broadened phase calibrator (J1832-1035: 0.78 Jy, ~165 mas Gaussian) is seen only on baselines
  < ~150-200 km. Referenced to EF, the e-MERLIN stations found nothing and lost all their data, although they
  detect it among themselves at fringe SNR 30-130. `[calibration.mbd].subarray_km` re-solves such nearby
  undetected antennas among themselves (`vlbipy/subarrays.py`); the baselines between sub-arrays are flagged in
  the per-source splits. A uv taper cannot help there: the long baselines have no phase solutions at all.
- e-MERLIN flux scale (`emerlin_scale`, EM178 2026-11-09): the 3C286 models are in `data/emerlin_calibrator_models` -
  CASA images (`*.clean.model.tt0`, used by CASA and dask-ms) and AIPS ones (`*.ICL001`). 3C286 observed by an
  outstation is always `SourceType.AMPLITUDE_CALIBRATOR` ("ampcal"; `sources.emerlin_amplitude_calibrators`, enforced
  by `Observation._assign_amplitude_calibrators` on every metadata load, over declared and inferred roles):
  `fringefit` solves every calibrator (fringe finders, references, amplitude and polarization calibrators), so 3C286
  gets its own mbd/mbd2 delays and rates (`mbd@3C286`), never another source's, and stays out of the SBD/bandpass.
  GG087A/B 2026-12-10: it had been `other` (the role inference judged detection by the whole array's median SNR - zero
  for a source only e-MERLIN and Jb observed; now the antennas detected) and was never fringe-fitted. The stretches
  of 3C286 that carry only noise on the e-MERLIN baselines (outstations off source without a slew log;
  `fluxcheck.no_signal_stretches`: 350 s of a 478-s scan) are flagged by the pre-calibration flagging
  (`flag.initial` -> `calibrate.flag_amplitude_calibrator_noise`), before any fringe fit: left in, they took the
  mbd SNR of DA/KN/PI from ~250 to ~7 (GG087A run17: unsolved, their 3C286 data flagged on apply). Every fringe-fit
  step (`initial_calibration`, `fringefit`) runs it again before solving (idempotent), so a run resumed after
  flag_smart_precal gets it too (GG087B run18 resumed there: DA's 3C286 LL delay was fitted to noise). The detector
  also judges each bin coherently (delay-spectrum peak over its mean, both hands): the amplitude ratio alone missed
  DA-KN/DA-PI noise on GG087B, where DA's weak signal gives 2.5-2.9 on source (noise 1.9; coherent score 3-6 vs
  0.4-0.9). The step repeats
  that flagging, refuses to solve without the field's own fringe solutions in the chain, then solves the phases per integration (`phase_solint = "int"`: CM's factor went x0.75 -> 0.62 -> 0.59
  -> 0.58 at 30 s, 10 s, 4 s and int with delays and rates fitted, KN 4%, JB 1%, DA/PI unmoved - phase wander within
  30 s on ~200 km at C band) and one amplitude gain per antenna, subband and hand over all 3C286 scans; the phase
  table is an intermediate. All on the baselines among the outstations and Jb (Jb solved too; `hold_reference` keeps
  it at 1), against the model scaled to Perley-Butler 2017 per channel; subbands without e-MERLIN data take the
  nearest one's (`spwmap`). Self-calibration then holds the amplitudes of those antennas (`gscale(bayes=True,
  fixed=)`: no correction, and they hold each IF's flux scale) while their phases solve - difmap's `selfant` fix would
  hold the phases too. `emerlin_check` compares the calibrated 3C286 amplitudes (scalar, per sample: phase-blind) with
  the model per antenna, subband and hand after the step and after self-calibration (`emerlin_check_<stage>.json`).
  The native setjy had read FITS models with |CDELT| (mirrored in RA) and never scaled to the catalogue spectrum;
  neither applies now. `setjy.predict` used exp(-2 pi i (ul + vm)) with the MS UVW, the opposite of the data and of
  `skymodel.predict` (+, verified on V589A): 3C286 point-reflected (2026-12-12). Closure phases on the e-MERLIN
  triangles (GG087A/B, bispectrum summed per triangle): data - model 13.7/17.9 deg rms, 3.8/4.8 with +. The phase
  step solves against the model, so the gains moved: emulated solve +1.5% CM (GG087A), up to +3% CM LL (GG087B).
  Left open: the closure amplitudes miss the model by ~12% rms per baseline (both hands, subbands, epochs; a point
  source fits 4.7%; neither epoch's UVW nor antenna positions are mirrored). GG087A's per-antenna medians hide it
  (5 antennas); GG087B without DA has 4 in RR, 3 in LL (PI LL flagged a priori: a triangle fits anything), so its
  check reads CM RR 0.94, PI RR 1.06-1.09 against LL within 0.5%.
- statwt (`solvers/statwt.py`, 2026-12-10): `estimator = "differences"` (default) measures the noise from second
  differences across channels and divides out the channel-noise correlation (`channel_correlation`: lag correlations
  of consecutive-integration differences, noise-like ones only; EVN correlator rho1 = +0.51, rho2 = 0.04): kappa = 6 -
  8 rho1 + 2 rho2 for the differences, inflation 1 + 2 sum (1 - k/N) rho_k (~2) on the weight, so the channel weights
  sum to the true weight of the subband average. Classic statwt (CASA's, `estimator = "classic"`) gave the subband
  average 2.0-2.7x its true weight on noise (the per-source splits measured 2.3-2.5x on every field), and 0.2-7% of it
  on 3C286 with uncorrected delays (SIGMA carried 15-20x into the MS); the new one 0.95-1.2 and 0.89-1.0 (validated on
  the GG087A 3C286 scan, off-source noise vs on-source). A residual delay of hundreds of ns still leaks a bright
  source into the second differences (GG087B 2026-12-11: DA's clock +635 ns on 3C286, its LL mbd found in noise at
  +184 ns; DA's weights 100-600x low, its e-MERLIN phases failed). `residual_phase_steps` takes out the delay a
  group of rows shares (baseline, subband, scan: `statwt_part_job` passes the groups) where the summed delay spectrum
  peaks above `shape * (1 + 5 / sqrt(rows))` times its mean (shape 1 + 2 sum |rho|), and kappa turns with it
  (6 - 8 rho1 cos theta + 2 rho2 cos 2 theta). Per-row derotation would fit noise (15% low): never per row alone.
  On the GG087B copy: DA's weights 0.02-1.1e5 -> 11-14e5, the other baselines 11-13e5 unchanged.
- A resume (`--from-step`) forgets the per-source steps after the split (`selfcal_*`, `joint_*`, `clean_*`,
  `epoch_products`, `final_plots`) and drops their tables; before, they stayed "done" and their self-cal tables
  became the priors of the re-solved step. A re-run of the AI distribution flagging restores its previous flags.
- Inverse phase referencing needs a target the fringe fit detects: IRAS1829 (~3 mJy) was detected by no
  antenna, so every target-referenced solution was flagged.
- difmap grids only |u|, |v| < 1/(4 cell) x (1 - 8/npix) (difmap-core `uv_limits`). The source-search map
  used cell = resolution/3, so it dropped every baseline longer than ~0.7 of the longest, and all the
  data of RSM06B, whose target was left with EF-WB only ("no data with the current selection/uv
  range"; no target image in any run before). `SEARCH_OVERSAMPLE` is now 5. Any map made with a
  coarser cell than resolution/4.6 loses baselines silently.
- difmap (and difmapy, an exact port of `ob_select`) flags an IF average when any selected channel in it is
  flagged: load channel-averaged (`freqavg="all"`, as the imaging and self-cal paths do) or select the
  unflagged channels.

## Calibration lessons (V589 rerun on a laptop, 2026-12-02)

- Weak-hand flagging from the scalar bandpass (`FlagNamespace.weak_polarizations_from_gains`): a hand solved in at
  most `WEAK_HAND_SOLVED_FRACTION` (1/4) of the solutions its other hand has is judged on the few pairs it has. V589A's
  CD LCP, 14x weaker in the 1 of 16 solutions it had, stayed in for one pass because the rule asked for 3 pairs.
- The "detected, so weak not dead" exemption (`_hand_detections`) also counts the instrumental fringe-fit solutions
  (`sbd`, `sbd2`, on disk): the second/third pass clears `obs._snr_surveys` and does not survey the flagged data again,
  so the exemption had no evidence and flagged V589C's KE LCP (level with RCP the pass before; SNR ~45 in all 8
  subbands of the instrumental fit).
- Worker pool (`workers.default_workers`): with the memory guard on, sized by CPUs capped by
  `resources.memory_limit()` (physical memory or cgroup limit), not by the memory free at start-up; the guard admits
  each job against the memory available then. On the Mac, 5.8 GB free at start (Xcode, Safari, a simulator) made a
  pool of 4 for the whole run; now 10, with up to 9 jobs running together. macOS "available" (psutil: free + inactive)
  matches Activity Monitor; `kern.memorystatus_level` counts active pages too and is not a substitute.
- Memory scheduler (`workers.MemoryScheduler`, 2026-12-05, GG087A/B + GG088 global campaign): one per process, it
  admits worker jobs and steps (`StepState.should_run` .. `mark_complete`), pauses the fastest-growing job below the
  reserve, restarts idle workers holding memory (15 idle workers held 23 GB of a 36 GiB user slice), stops the
  largest below half of it and re-runs only that job in a fresh worker (the pool keeps its listener; workers send
  their pid on connect so connection i is process i). Other vlbipy processes are seen through
  `memory_ledger` (one file per pid, removed on exit). Campaign projects calibrate in their own threads
  (`VLBIObs._calibrate_projects`); `plot_read`'s shared read is thread-local and pyplot's figure registry is locked.
  The CLI re-execs itself under `systemd-run --user --scope` (`memory_scope`) on Linux with a user manager.
- `time` phase referencing self-calibrates its references in turn, like `sequential`, so `PhaseRefPlan.apply_to`
  now keeps a later reference's tables off the earlier ones (it returned None = every field): V589A's J1355-6326
  had J1346-6024's residual self-cal applied back, rms 0.97 -> 2.2 mJy/beam (DR 278 -> ~125). The epoch summary
  quoted the self-cal session image (before), hiding it; the campaign's per-epoch DR before/after showed it.
- `[sources]` names are checked against the data: a declared name one or two characters off an observed source
  without a role warns as a likely typo (`--phasecal J346-6024` ran with J1346-6024's role inferred).

## Image-quality lessons (V589 target images blurred, 2026-12-02)

- The DATE of a UVFITS row is the middle of its integration, one value for all baselines (`_integration_times`),
  deliberately not TIME_CENTROID as casacore writes: after averaging that is a weighted mean, different on every
  baseline. Difmap takes equal dates as one integration: ES116A G2 (2026-12-20) had 20617 instead of 2214, and a
  self-calibration of 1013+2449 threw away 74 % of the data unless loaded with `observe file,10`. In sets imported
  from FITS-IDI, TIME_CENTROID is also half an integration later than the time of the UVW (which is TIME).
- UVFITS export (`solvers/uvfits.py`) groups the spectral windows of a time-baseline group by DATE per baseline
  (`_time_baseline_groups`), deliberately not as casacore: casacore sorts on TIME_CENTROID, which differs between
  spws after time averaging (0.3 s median on V589's splits), its groups broke into 1-2 IFs and it copied the IFs
  after a group's last from the next row - another baseline. 26-28 % of the unflagged samples of every V589 UVFITS
  belonged to another baseline (+37 % "unflagged" data; CD's flagged LCP looked alive). `casatasks.exportuvfits`
  does the same on such splits. The split now writes measurement sets only (`[export].export_uvfits = false`).
- Fringe rates and phase referencing (`phaseref.py`, `[phase_referencing].rates = "connect"`): the sign, scale,
  reference time and frequency of the rates were right (on a bright fringe finder 3 min apart they predict the
  phase: 32 -> 19 deg), but an atmospheric rate fitted over a 100-s scan does not predict the phase 3-6 min later
  at X band: between two scans of a calibrator the phase changed by 46-76 deg rms, 57-74 deg after removing the
  rate-predicted part, even at fringe SNR > 1000. Rates now correct their own scan (a field with its own fringe
  solutions takes only those: CASA's gainfield list blended the other calibrator's extrapolated phase into each
  calibrator's scan ends) and receivers take phases *connected* between scans.
- `interpolate` picked the branch of the references' phase difference per receiver scan; V589's difference
  (J1346-6024 - J1355-6326, 3 deg apart) drifted 230-1600 deg over the track, so the branch flipped 2-13 times per
  antenna: each flip a ~180 deg jump of the target (x = 0.497). Rate-aware, the difference jumped 53-173 deg
  between scans (unwrappable); connected, 5-44 deg. It is now unwrapped across the track (`unwrap_robust`), smoothed
  (`differential_window`), and every calibrator solution is moved to the receiver's direction, so every calibrator
  scan samples the receiver (no `max_gap` fallback to one calibrator for a third of the target scans; A no longer
  needs the `time` strategy). Target natural-weighted SNR: A 9.7 -> 13.6, B 12.8 -> 20.9, C 3.8 -> 5.7,
  D 14.2 -> 17.1; check source J1417-5950 (phase-referenced, 0.5 Jy): peak 173 -> 302 mJy/beam, 4.1 -> 2.55 mas.
- The difference is not a calibrator position error (a 2-parameter geometric fit varied -0.3 to +8.6 mas between
  epochs, residuals 40-200 deg) and its absolute turn count cannot be fixed from the calibrators (differential
  group delays 0.06-0.2 ns per scan = several turns). At x ~ 0.5 a wrong turn is a constant ~180 deg per antenna:
  with two equally valid branch conventions V589A's target SNR was 21.8 or 13.6. A whole-track phase self-cal of
  the target (one phase per antenna) recovers it (SNR x1.5-2.5; 1.2-1.8 at empty positions, the bias control).
- Source roles: with targets declared, an undeclared revisited source is a check source (`infer_source_roles`;
  `.source_roles.json` is versioned, `SOURCE_ROLES_VERSION`). A check source at SNR >= `[selfcal].check_min_snr`
  is phase-self-calibrated (`check_solint`, 30 min) and its phases go to the targets only
  (`SelfcalNamespace._refine_from_check_sources`): V589A target SNR 13.6 -> 17.5 with J1417-5950's.
- Modelfit keeps up to 5 Gaussians by default (`[imaging].max_components`, `[selfcal].model_components`), each one
  past the first only at 5 sigma and 1 % lower reduced chi-squared: V589's phase calibrators had structure one
  Gaussian left in residual sidelobes (J1346-6024: reduced chi-squared 24-237, emission 50-60 mas SW).

## Multi-epoch joint models (V589 combine, 2026-12-02)

- `combine` levelled the epochs by the total flux of each epoch's own model before concatenating them, and scaled
  the joint model back by own-model / joint-model total. With multi-component fits, broad components that only the
  shortest baselines constrain held 0-1.7 Jy of J1346-6024 (totals 1.3-4.8 Jy, x3.6; the visibilities x1.6): the
  joint model was built from epochs mis-scaled by up to x2. Levels now come from the visibilities
  (`campaign.baseline_amplitudes` -> `epoch_factors`: robust fit log a(epoch, baseline) = log f(epoch) + log
  S(baseline) over baselines shared by two epochs or more), and the joint model goes back to each epoch scaled by
  the level its data were divided by. Read Stokes I from the parallel hands only: averaging all four
  correlations halves the amplitudes except where a hand is flagged (an artefact that looked like a station error).
- `check_variability` (replaces `check_flux_scale`) splits each source's epoch factors into a part common to all
  sources (median; calibration) and the source's own (variability), and per epoch the short/long-baseline trend.
  Warnings: an epoch's flux scale (V589A x0.77, V589D x1.31 in both phase calibrators and the fringe finder); an
  epoch's short- vs long-baseline calibration when two sources show the same trend (V589D x1.30 / x1.55 - which
  the multi-component models had taken as extended flux); a variable source (1057-797 x0.54-1.74, J1346-6024
  x0.89-1.23; J1355-6326 within 5 %); a structure change of one source alone.
- One joint structure degrades a variable calibrator: refitting the same data, J1346-6024 fits worse in every epoch
  with its joint refinement than without (reduced chi-squared x1.3-2.3, DR r2 330 -> 111 in A), while the steady
  J1355-6326 gains (C: DR 991 -> 1169). Only the warning for now (time-variable models to come).
- `[selfcal].joint_skip_variable` (true): a calibrator the check finds variable gets no joint model (each epoch keeps
  its own self-calibration), and an epoch where one source alone changed shape is left out of its joint model.
- Modelfit seeding (`fit_image_model`, MODELFIT_REVISION 5): the brightest residual pixel can be a sidelobe of
  emission no component describes yet. On an 8192-px map V589C J1355-6326's 5th component was seeded 3 mas from
  the core (a point there fits to zero flux) and rejected, leaving its halo in the residuals (DR 149). When the
  brightest seed is rejected or gains nothing, up to `SEED_ALTERNATIVES` further local maxima (2 beams apart) are
  tried: the 25-mas one took the reduced chi-squared 9.1 -> 5.7, DR 1462. Compare fits, not only images.

## Calibrated amplitudes across time and subbands (V589, 2026-12-03)

- Only AT, MP and PA have a measured Tsys, one value per 64-MHz IF (spw 0-3 / 4-7); the other LBA stations carry
  1.0. Neither the scalar bandpass (one gaincal factor per antenna and subband) nor the Bayesian per-IF gains
  (corrections only for stations "clearly off" against a 10 % prior) removed per-subband steps of 1-3 %.
- V589B, rain at the ATCA (raw Tsys 60 -> 250-430 K): the AI Tsys repair's opacity rule raised AT's Tsys to a power
  fitted per subband (1.58-1.86), the applied Tsys reached 3x the measured one; AT's amplitudes came out x0.83 /
  x0.91 / x1.31 in three stretches (identical on both phase calibrators, whose per-scan amp self-cal removed it -
  the target got none), with a ~15 % step between its lower and upper four subbands. `plan` now uses the median
  exponent of the antenna's subbands for all of them (or none when the rule fires in fewer than half).
- `solvers/ampcal.py`, `SelfcalNamespace._amplitude_from_calibrators` (step `ampcal`, after the final split of the
  self-cal stage): per scan, the ratio of each subband to the mean of the subbands on every baseline (no model:
  structure varies <= 1 % across 128 MHz) solved per antenna; static levels from every calibrator (applied where
  > 2 sigma); time behaviour per subband and, from the calibrators' `selfampt` tables, per band, kept only where the
  phase calibrators agree: curves correlated >= 0.5 over the observation, both > 2 sigma, within 50 % of each
  other, then the smaller (minmod). A sign test alone passed 9-21 % for stations whose curves are uncorrelated
  (model errors). `ampcal_subband` goes to every field, `ampcal_band` to the receivers. V589B: AT only (and MP's
  own Tsys rise, 9 %); V589A: no time behaviour, static <= 1.2 %.
- Time behaviour = gate x values. Gate (`episodes`): the calibrators' 30-min smoothed curves correlate (>= 0.5)
  and depart the same way, each > 2 sigma, in >= half of an antenna's subbands, widened by window/2; no ratio
  test (V589D KE: x1.25 on J1355, x1.6 on J1346 for hours - a 50 % ratio test cut 40 min out, a 30 % jump on the
  target). Values (`combine`): each calibrator's scans interpolated (`interpolate`), their error-weighted mean
  where they agree within 2 sigma of the difference, else the smaller departure (minmod), else 0. V589B AT's
  half-band step (lower vs upper four subbands, +15..+25 % at 7.97-8.8 h, +5..+11 % at 9.1-9.9 h, the same on
  both calibrators scan after scan, not in AT's Tsys, barely in its autocorrelations): smoothed minmod values began
  13 min late and moved in 20 % steps; per-scan minmod tested per subband passed some subbands only and re-centring
  halved it. Leave-one-scan-out, smoothed / interpolated / pooled estimates all leave 4-5 % (15 % uncorrected).
- The `selfampt` tables repeat each scan's solution on every integration (`solutions` collapses the runs: the
  scan-to-scan noise was 0 and every departure significant), and hold unity gains where a station had no data
  (V589D HB, not up until 6.5 h: half its rows 1.000, 23 % steps). difmapy's boolean `used` counted the constant
  Bayesian gscale as applied everywhere, so `flag_uncalibrated` flagged only part of them (1432 of ~3750 on J1355,
  none on J1346) and the median normalisation counted them (a station with < 50 % coverage kept its raw level).
  difmapy now counts corrections per entry (`nsol`); an export since the snapshot marks as used only what that
  solve solved: those times are flagged, out of the median, and null in `.ampt.json`. ampcal still keeps only
  solutions of scans where the antenna has data in its own subband measurements (`covered`), for older tables.
- Per-scan per-subband changes of 2-14 % beyond the thermal noise are not shared by the two calibrators (and not
  source structure, not autolevel/accor): no calibrator can transfer them; the consensus rules keep them out.
- Static subband levels differ between sources on AT (V589B, after the static correction, lower-minus-upper half:
  J1355 +1.0..+1.5 %, J1346 -0.5..-1 % every hour, while the two are observed minutes apart; per-scan errors 0.06-0.2
  %; R and L differ): source-dependent, so not an antenna gain any calibrator can transfer. The static level is the
  SNR-weighted mean over every calibrator scan (V589B AT weights J1346 0.54, 1057-797 0.32, J1355 0.13), so J1355
  keeps ~2 % AT-PA / AT-MP subband steps, and any change of the brightest calibrator's self-cal moves them (a
  `--from-step split` re-run on flags of earlier runs gave J1346 a 0.1 % different flag set, beam 5.54 vs 5.28 mas,
  other Bayesian gains: J1355's AT-PA steps changed by ~1 point in every hour).
- Phase-reference gaps (`solvers/phaseref_gaps.py`, step `flag_phaseref_gaps`, after the self-cal stage's split):
  a receiver scan is flagged for an antenna, hand and subband when no reference scan of the run next to it on one
  side (reference scans up to the neighbouring receiver scan; fringe finders end a run, receivers before the first
  reference are passed over; nothing after the last receiver scan = extrapolation) has an unflagged visibility of
  it, read on the references' calibrated splits. The smart pass's own extension (`receiver_commands`) saw only
  the flags it set: V589 kept 8-164 target cells per epoch with no reference scan on one side (a-priori, AI,
  Tsys, ampt "no signal", absent antennas). "any" (default) keeps a target whose run still has the other
  reference (V589 B T B A T A: A 2 min further); "every" flags next to any lost scan (3-13x more). Baseline-only
  reference flags (outlier/AI passes) are not carried: both antennas stay solved. The derived self-cal tables
  bridge lost scans with the coarser solints' value (0-5 deg scan-to-scan on V589): left unflagged.
- Checking uniformity of calibrated target data: per baseline, robust std of Re/Im x sqrt(w) per subband and hour
  over the baseline's own (V589 after the fixes: 0.99-1.01, no excess kurtosis). Mask flagged samples as
  `complex(nan, nan)`: `np.where(flag, np.nan, vis)` keeps imaginary parts of 0, which fake low noise and high
  kurtosis wherever more data are flagged.
- `flag.tsys_excess` (step `flag_tsys_excess`, `[flagging].tsys_excess_factor` 4): an antenna on the targets while
  its raw Tsys exceeds 4x its median (V589B AT ~8.6-10.5 h); the calibrators keep those data.
- Read Stokes I from the parallel hands only when measuring amplitudes yourself: averaging all four correlations
  halves them except where a hand is flagged.

## Flux scale and phase transfer: where each rule lives (2026-12-09)

The science is in `reduce-vlbi-data/references/calibration-accuracy.md`; this is where the code enforces it.

- **Only targets and check sources take a reference's solutions** (inverse phase referencing: the phase calibrators
  and check sources). `phaseref.receivers_of` picks `PhaseRefPlan.receivers` by role (never a fringe finder, a
  source of role `other`, a polarisation calibrator or an undeclared source; nothing beyond `max_separation`).
  `phaseref.transfer_chain` gives every other field its own fringe solutions (`<table>@<field>`) or nothing, in both
  rate modes; `PhaseRefPlan.apply_to` restricts a reference's self-cal tables for every strategy, `single` included;
  `SelfcalNamespace._apply_to` keeps any other non-finder source's tables on itself. Instrumental tables (sbd,
  bandpass, `ampcal_subband`) and `emgain` still go everywhere. Tests: `test_transfer_chain_gives_no_other_field_*`,
  `test_only_the_targets_and_check_sources_*`.
- **Phase connection**: `connect_phases` takes the turns between two solutions from `ambiguity_rates` (median over
  `AMBIGUITY_WINDOW`, trusted below `AMBIGUITY_TOLERANCE` = standard error x gap); the rates are not extrapolated.
- **e-MERLIN**: the field is the amplitude calibrator (`obs.sources.amplitude_calibrators`);
  `CalibrateNamespace._flag_without_signal` flags noise-only 3C286 stretches, then `_emerlin_coverage` counts the
  data before the solve (`fluxcheck.coverage`; < 3 antennas -> skipped), and the solve needs `mbd*@<field>` in the
  `transfer_chain` (warned and skipped without); `_complete_emerlin_table` writes
  moduli only (amplitudes, never 3C286's phases); `emerlin_antennas` holds only the antennas in the table's `factors`;
  `difmap.anchor_shift` / `MAX_ANCHOR_SHIFT` refuses a hold that moves the free stations; `fluxcheck.model_plot` draws
  `plots/emerlin/`.
- **Check sources**: `SelfcalNamespace._check_assignment` (nearest, closer than the phase calibrator,
  `check_max_separation`).
- Data flagged by an earlier wrong apply come back only with `--from-step apply --restore-flags`.

## Smart outlier flagging (2026-11-11) (solvers/smart_outliers.py, difmapy.outliers)

- `vlbipy flag smart-outliers [--field F --column data|corrected --sigma --antenna-sigma --no-phases --dry-run]`,
  `FlagNamespace.smart_outliers(stage=precal|phasecal|target|manual)`; `DaskMsFlagOps.smart_outliers` only (other
  backends: `smart_enabled()` False, the pipeline keeps tfcrop / per-baseline outliers). Statistics live in
  difmapy (`difmapy.outliers`, also behind difmapy Shift+S); this side bins the MS (worker jobs over row blocks,
  parallel hands, CORRECTED through the deferred view) and turns masks into `flagdata(mode="list")` commands.
- Pipeline: `flag.initial` -> stage precal (raw FF+PC, `align_phases`, complex values); `flag.outliers` ->
  off_source (first pass) + stage phasecal on `phaseref_plan().references` (targets without phase referencing),
  phases tested; steps `flag_smart_phasecal[_reweighted]`; stage target (targets + check sources, amplitudes only
  unless `target_phases`) in `SelfcalNamespace.run_all` before `export.per_source`, or in `_selfcal_then_split`
  when self-cal produced nothing. Steps are in `STEP_ORDER`. Reports: `flags/<code>.smart_outliers.<stage>.json`.
- Superseded when enabled: tfcrop (initial) and the per-baseline spike pass of `flag.outliers`. Kept: a-priori,
  autocorr, quack (targets are too faint for the smart pass to see their slews), weak polarizations, band edges,
  off_source (transfers the slew times to faint fields), AI distribution flags.
- Every departure is split along the reference (projection: unbiased at low SNR, unlike `|V|-|M|`) and across it,
  each part with its OWN robust noise (Gaussian MAD per scan, followed over the trend window): raw/phase-referenced
  phases scatter 1.5-3x the thermal noise (atmosphere), and a shared noise let that hide 3/4 of a 20% amplitude
  drop (synthetic). So raw data are tested on the complex values (`use_phases=True`, precal stage); targets stay
  amplitude-only unless `target_phases` (RSM07: a redistribution, not a clear gain). All checks and numbers:
  `docs/smart_outliers_appendix.md`.
- RSM07 (separate noises): raw FF 4.1% / PC 3.8%, calibrated PC 4.8% (WB still slewing in bins 1-2 of ~30% of
  the PC scans: 5%/57% of its amplitude), target 13.6% (amplitude only). A second pass finds <0.06% (target
  0.25%). Floors matter: on the bright calibrated FF a 3-deg tolerance flagged 34% (DE 66%, HH 52%).

## Command line and API layout (2026-12-21)

- `vlbipy -h` lists the commands in groups (`COMMAND_GROUPS`); `vlbipy COMMAND -h` shows only the options that
  command usually needs, and `--help-all` every one (`_Options.add(..., basic=False)` hides an option from `-h`).
  An option added to `_project_options` is shared by every project command: decide which commands show it.
- `run(to_step=...)` / `--to-step`: `VLBIObs._checkpoint` raises `errors.PipelineStopped` (a `BaseException`, so
  the `except Exception` guards of the steps let it through) after every fan-out call once the step is done in
  every project, or at a stage end (`ai_flag_distribution`, `split`) when a step the project does not need never
  ran. `STEP_ORDER` is not the execution order (the a-priori flags run before `ai_prediagnostic`, the
  self-calibrations before `flag_smart_target` and `split`), so the stop is decided on the recorded status, not
  on the position in the list.
- `calibrate.apply()` runs again when `obs.gaintables` changed since it was applied (its inputs are recorded);
  `obs.calibrate()` is the pipeline's first pass (a_priori, instrumental, apply); `obs.export()` is the UVFITS
  of every source, made from its split. A command without `--backend`/`--network` uses those of the previous run
  (`VLBIObs._adopt_saved_setup`), and `vlbipy image -t` names the sources to image without declaring roles.

## File names of one source (2026-12-22) (products.py)

- `<code>_<role>_<source>.<what>` (`target`, `pcal`, `fringefinder`, `check`, `ampcal`, `polcal`) in `calibrated_data/`,
  `images/`, `combined/data|images` and for the set of another phase centre (dask-ms). No role: `<code>_<source>`, which is
  also what every version before this one wrote. `plots/` and `selfcal/` (`<code>.<source>.*`) have no role in the name.
- Never build such a name by hand. Reading: `obs.product(directory, source, suffix)` (without an observation:
  `products.find`, `products.images`), which also finds it under the older name or another role. Writing:
  `obs.claim_products(directory, source)`, which renames what is there first, so that a source never has two splits.
- Backends do not know the roles: `outputvis`, `imagename` and `split_ms` give them the paths. A command that was not told a
  role (`vlbipy image -t`) must not rename to a name without one: `claim` keeps the name on disk.

## Closure model for self-calibration (2026-12-22)

- `[selfcal].model = "closure"` (off by default): `backends/difmap.closure_model` gives the calibrator difmapy's
  `closurefit` model, held (`freepar` 0) while phases, gscale (`models=("current",)`) and the scan amplitudes are
  solved, then freed. It is written to `selfcal/<code>.<source>.closure.mod`; `image_source(start_model=...)` tries it
  next to the usual fit from one Gaussian and keeps the lower chi-squared (the greedy fit alone threw it away).
- Do not refit it to the visibilities between the gain solves (that puts the station errors back), and do not give it
  fewer components than `[selfcal].model_components`: the model pass asks for 3, 3C345 then has a reduced closure
  chi-squared of 20 and T6 x5.8 (`_model_calibration` takes the larger number, `CLOSURE_MAX_RCHISQ` refuses the rest).
- Closures are blind to what closes: HH's phase went -31 -> +20 -> -29 deg within one 5-min scan of 3C345 (RSM07) with a
  closure chi-squared of 0.4 on its baselines, and put stripes across the image. One solution per scan cannot follow it,
  and the ladder stops at its first useless step. `fast_phase_selfcal` tries 2min/1min/30s whatever the step before gave,
  only on sources whose phases stay local; `phase_stability` (difmapy `station_variations`) names such stations and
  the report shows them in a red box on every page (`comments.fast_phase_comments`, data kind `fast_phase`).
- `drop_unrepeated` (closure mode) leaves out components whose flux differs between independent parts of the data. The
  limit, 15, was set on six calibrators against public VLBA maps; the default mode's models fail it often.
- `[selfcal].targets = "auto"`: a target with SNR 20 per scan on three quarters of its long baselines
  (`difmap.long_baseline_snr`) is self-calibrated on itself (`calibrate_target`, step `targetcal_<source>`, table
  `selfcal_<source>` applied to it only, its split updated in place): phases, then the Bayesian gscale; with phases
  alone a 15% station error bends the image model (3C395 wrong in 2 of 6 trials). Always against its closure model: from a model
  fit of the phase-referenced data 3C395 self-calibrates to a dynamic range of 86 on a wrong structure. Positions
  come from `images/<code>_target_<source>.phaseref.fits` (`self_calibration` in the image record), not from the images.
- One 10-s sample of nothing (DE, 5e-4 Jy) weighed 1700 times its baseline's others after `statwt` and was 45% of the
  chi-squared of 3C395: every fit bent to it. `statwt.outlying_weights` and `difmap._flag_heavy_samples` refuse weights
  over 100 times the median. A chi-squared that rises when it cannot (gscale with the model held) is worth a look.
- A station with a constant phase drift per scan on a target (HH on 3C395: up to 5.8 mHz; one turn between calibrator
  scans 5 min apart is 3.3 mHz) is not weather: the phase transfer has connected it with a wrong number of turns.
- Judge a self-calibration by `obs.closure_stats()`, not by the visibility chi-squared: only the first cannot be
  improved by the gains.

## No CASA in a dask-ms run (2026-12-19)

- `DaskMsBackend.__init__` imports no CASA: `tasks` is `NativeFlagTasks(SerialTasks(LazyModule("casatasks")))`, `tools` is
  `compat.NativeTools`, and it calls `set_default_engine("native")` (workers inherit it). This wiring existed (408f6e8,
  348749f) and was lost in 922b145 ("dummy to drop"). `tests/test_daskms.py::test_the_backend_works_with_no_casa_installed`
  runs the backend with casatools / casatasks / casacore blocked and checks dask-ms is never imported: keep it passing. The dask-ms library is
  not used at all (the zarr store and `obs.data` were removed on 2026-12-21); the name of the backend stays.
- New code reads tables with `msio.open_table` (row-major) or `msio.table_tool()` (casatools-like), never
  `import casatools` / `casacore.tables`. Metadata: hook `_ms_summary`; rows of the solve window: hook `_usable_rows`.
- Small tables (calibration tables) are edited natively by rewriting them (`writer.edit_table`; `compat.table`
  addrows / removerows / copyrows / putcol of strings); tiled columns are removed by `Table.remove_columns`.
- Writes the native engine cannot do (IncrementalStMan FLAG_ROW of a CASA-written MS) switch that table to casacore
  (`msio._WritableNativeTable`). `LazyModule` logs "... loaded" when a step does need CASA.
- difmapy does `import casatools` inside `load_ms` and `save_caltable`. `backends/difmap.py` wraps those two with
  `compat.with_native_tables`, so they get the native table tool under the native engine. `obs.save_flags()` and
  `obs.save()` (notebooks) are not wrapped and still need casatools.
- Reading scattered rows: `Table.getrows` (reads across small gaps; run by run was 30 times slower on a split whose
  subbands are interleaved).
