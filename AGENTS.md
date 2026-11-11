# vlbipy development notes

## Build & test

- Editable install in `/home/marcote/.venv` (`uv pip install -e .`); `difmapy` is the sibling checkout.
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q` (zarr's auto-loaded pytest plugin breaks start-up
  with an older numpy). The AI mode has its own synthetic-data tests in `tests/test_ai.py`. On the macOS machine use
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
- e-MERLIN flux scale (`emerlin_scale`, EM178 2026-11-09): the 3C286 models are in
  `data/emerlin_calibrator_models` - CASA images (`*.clean.model.tt0`, used by CASA and dask-ms) and AIPS ones
  (`*.ICL001`). The step solves the phases, then one amplitude gain per antenna, subband and hand over all 3C286
  scans, on the baselines among the outstations and Jb (Jb solved too; `hold_reference` keeps it at 1), against
  the model scaled to Perley-Butler 2017 per channel; subbands without e-MERLIN data take the nearest one's
  (`spwmap`). Self-calibration then holds the amplitudes of those antennas (`bayes_gscale(fixed=)`: no correction,
  and they hold each IF's flux scale) while their phases solve - difmap's `selfant` fix would hold the phases too.
  `emerlin_check` compares the calibrated 3C286 amplitudes with the model per antenna, subband and hand after the
  step and after self-calibration (`emerlin_check_<stage>.json`). The native setjy had read FITS models with
  |CDELT| (mirrored in RA) and never scaled to the catalogue spectrum; neither applies now.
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

