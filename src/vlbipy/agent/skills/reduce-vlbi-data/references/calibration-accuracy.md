# Calibration accuracy: flux scale and phase transfer (S13, S17)

What decides whether the flux density, size and detection of a phase-referenced target are right, and how to check
it. A low image noise is no evidence: the noise scales with the flux scale.

## Comparing two reductions of the same data

- **Calibrator flux densities first**: they test the amplitude scale. A factor that every source of an epoch shares
  is the scale (a-priori calibration, or a station held in self-calibration), not the target.
- **Target peak / rms (SNR), not rms**: a flux scale x0.5 halves the rms too and looks "better".
- **Image the target on each sub-array** (e.g. EVN-only, VLBA-only, the whole array) with the same calibration. When
  amplitudes and phase transfer are right, every sub-array gives the same flux density within the noise. One
  sub-array several times fainter points to the phase transfer on its stations; all of them low by one factor points
  to the amplitude scale.
- **Sizes only once the fluxes agree**: a source fitted while some baselines are decorrelated or scaled differently
  gets a biased size (in either direction, depending on which baselines lost amplitude).
- Follow the data step by step: calibrator fluxes after the a-priori calibration and after self-calibration, the
  fraction of each source's data that every applied table flags, and which tables each source actually received.

## Which fields take which solutions

- **The phase calibrator's solutions** (fringe phase, delay and rate, and its phase and amplitude self-calibration) go
  to the **targets and check sources only** (inverse phase referencing: from the target to the phase calibrator and
  the check sources). Never to fringe finders, flux, bandpass or polarisation calibrators, or any source outside the
  phase-referencing cycle: those take their own solutions, or none.
- Why: interpolated reference phases model the atmosphere and clocks in the reference's direction at its scan times.
  Tens of degrees away they are wrong phases, and every gap in them (a reference scan an antenna missed, a source
  observed while the reference was not) is "no solution", which applying the table turns into flags. A flux
  calibrator 76 deg from the phase calibrator lost every visibility that way, and with it the flux scale it was
  observed to set.
- **Instrumental terms** solved on calibrators (instrumental delays, bandpass, subband levels) are antenna
  properties: they go to every field. So do flux-scale corrections, **as amplitudes only**: a flux calibrator's phases
  serve to average its own data coherently and correct nothing anywhere else.
- Data flagged by a wrongly applied table come back only from the flag version saved before the apply: re-solving on
  the flagged data cannot recover them.

## Connecting the phase between reference scans

- Between two solutions of the phase calibrator the phase change is known modulo one turn. The shorter way round is
  right only while |rate x gap| < 1/2 turn.
- **Clock rates** are steady and can be large. A clock drift gives a fringe rate proportional to the observing
  frequency; 1-3 mHz at C band (seen on several VLBA stations) is 130-390 deg in a 6-min cycle. Taken the shorter way
  round, 40-90% of those intervals were a turn off, the target phase at mid-gap half a turn wrong. The target was
  seven times fainter on the VLBA-only image than on the EVN-only one, and as bright once connected correctly.
- Take the number of turns from the rates, but from a **robust running median over ~1 h**, not from each scan's
  rate: at X band a single scan's rate is mostly atmosphere and predicts the next scan worse than no rate at all.
  Trust it where the standard error of that median times the gap is below ~1/4 turn; elsewhere keep the shorter way
  round. Then interpolate the phase linearly along the connected curve; do not extrapolate each scan's own rate across
  the gap. AIPS CLCAL's `INTERPOL = 'AMBG'` resolves the ambiguity from the rates in the same spirit.
- Check per antenna the fraction of intervals where the median rate predicts more than half a turn: those antennas
  lose the target if the connection is wrong. Longer cycles and higher frequencies make it worse.

## Check sources

- Use a check source's phases to refine the target only if it is **closer to the target than the phase calibrator**
  (and within ~1 deg), and use the nearest one only: its corrections then describe the target's direction better.
- A check source a few degrees away describes another direction. One 3 deg away, with 30 deg rms of phase
  corrections, applied on top of a nearby check source's refinement, cost a target 12% of its flux.

## Holding stations in amplitude self-calibration

- Hold a station's amplitudes (phases still free) only when its scale was set on a flux calibrator (e-MERLIN on
  3C286), and only the antennas that solve actually solved. A solve without data leaves unit gains; holding those
  anchors the whole array to their a-priori amplitudes.
- Measure what a hold does: the median correction of the free stations per subband. If holding moves the rest of the
  array by more than ~20%, the held stations' scale is wrong: release the hold, let the median station set the scale,
  and report it.
- Check each station's a-priori SEFD (Tsys / DPFU together: some ANTAB files record the Tsys on another scale and
  compensate in the DPFU) against its nominal value and against the other epochs of a campaign. One held station,
  whose ANTAB had a DPFU tenfold off the other epochs' and a scale ~3x off in power, moved every other station by
  x0.57: every flux density of the epoch came out 2.2x low.
- With nothing held, the array finds such a station itself: a gain scale solved on a bright, compact calibrator
  with each station left out of the source model in turn recovered offsets of x1.8 and x3 to ~5%, and the
  median station kept the flux scale. A well-measured offset of 15-25% is a real error too: correct it, and
  leave alone only what is no better measured than the a-priori accuracy (~10%).

## e-MERLIN flux scale on 3C286: data first

- Decide whether e-MERLIN took part from the data, not the antenna table: the table lists every scheduled
  station, and the outstations can appear there without a single visibility.
- Before solving, count the unflagged 3C286 data on the e-MERLIN baselines, per antenna and subband, as the flags
  stand after the main calibration. Outstations in global and EVN runs may record only a few subbands (seen: 2 of
  16), and a phase-calibrator table applied to 3C286 can flag the rest.
- Fewer than three antennas with data leave no closed triangle for antenna amplitudes: skip the step and let them
  self-calibrate with the rest of the array. If Jb has no data, use the outstation with the most as the reference.
- A scan observed only by e-MERLIN and Jb needs a reference antenna among them: a survey or fringe fit referenced to
  a station absent from that scan finds nothing.
- Outstations can carry unflagged noise while off source (seen: 5 of 7.5 min); a solve averages it into the gains,
  a fringe fit loses the source in it (SNR 250 -> 7, or a delay 450 ns off). Flag such stretches before every
  fringe-fit step (a resumed run too), per baseline, from the raw amplitude's mean over its scatter per channel
  (~1.9 for noise) with the delay spectrum across the channels: the first cannot tell noise from a weak antenna's
  signal (SNR ~2/sample: 2.5-2.9), the second can. Check the log line.
- 3C286 observed by e-MERLIN outstations is the amplitude calibrator, whatever role a schedule or an inference gives
  it: the fringe fit solves its own delays and rates (applied to it alone, as for every calibrator), and it stays
  out of the instrumental delay, the bandpass and every other source's solutions. Left without fringe solutions it
  keeps residual delays and rates (seen: 15-40 ns, 3-5 deg/s on the longest baselines): a turn of phase across a
  32 MHz subband, ~100 deg within a 30-s phase solution; the amplitudes are then solved from a decorrelated average.
  A role inference that judges detection by the whole array's median SNR calls a source seen by a subarray
  undetected: judge it on the antennas that observed it.
- A delay and rate per scan do not end the decorrelation: the phase on ~200 km baselines at C band wanders within
  seconds, and 30-s phases still lowered one antenna's factor by 20-25%. Solve the phases on every integration
  before the amplitudes (bright calibrator: SNR to spare); a factor that moves with the phase interval, or differs
  between subbands or hands by more than ~5%, is decorrelation.
- Expect some antennas or hands without a solution, and report them as such: one hand solved and the other not
  is common when the data are weak.
- After the step, plot amplitude and phase against time and frequency on every e-MERLIN baseline, data and model
  together. The data/model ratio per antenna, subband and hand should be 1 within ~5%, per baseline too (one
  antenna with mutually inconsistent baselines shifts its neighbours'). Again after self-calibration.
- At a band without a model image: scale the nearest band's model to the Perley-Butler flux density at the observed
  frequency, or calibrate e-MERLIN like the other antennas. A point-source model is wrong on baselines that resolve
  3C286.

## Symptoms

| Symptom | Likely cause | Action |
|---|---|---|
| Target several times fainter on one sub-array's image than on another's; calibrators and a nearby check source fine | phase connected on the wrong turn between reference scans (steady clock rates of a few mHz on that sub-array's stations) | connect on the turn the median rates predict |
| Every source of an epoch fainter than in another reduction by one factor, the rms lower by the same factor | amplitude scale anchored on held stations: a wrong a-priori, or unit gains from a flux-scale solve without data | compare SNR, not rms; hold only solved antennas; refuse a hold that moves the array > 20% |
| A flux calibrator or fringe finder loses all its data when the calibration is applied | a phase-calibrator table applied to it: no solution in its gaps | phase-calibrator solutions to targets and check sources only; restore the flags from before the apply |
| A flux-scale table with unit gains for every antenna | no unflagged data on those antennas' baselines (flagged earlier, or only a few subbands recorded) | count the data before solving; do not hold those antennas |
| Target flux drops after the check-source refinement | a distant check source (another direction) applied, perhaps on top of a near one | the nearest check source only, closer to the target than the phase calibrator |
| A fringe survey finds nothing on a scan only a sub-array observed | the reference antenna is absent from that scan | pick the reference among the antennas present |

## Visibility weights

- The a-priori weights already follow the radiometer equation (correlator weight x integration x 2 x channel width,
  scaled by Tsys and gain tables). Measured weights add what no a-priori weight knows: an antenna noisier than its
  Tsys says, and correlated channels.
- Correlator channels are not independent: a window couples neighbours (seen: rho1 = +0.5, ~0 beyond). Any weight
  that treats them as independent overstates the weight of a channel average by 1 + 2 sum rho_k (~2): measure the
  correlation on noise (consecutive-integration differences cancel a steady source) and take it out.
- CASA statwt's scatter about the mean counts as noise everything not constant across the band: a residual delay
  on a bright field (weights 15-400x too low), bandpass ripple, structure. Second differences across the channels
  cancel all that (their variance is 6 - 8 rho1 + 2 rho2 times a channel's). Check weights against the noise of
  the channel average, measured independently, on a noise-only stretch and on a bright one: both should give 1.
