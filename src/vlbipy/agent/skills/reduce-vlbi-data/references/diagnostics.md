# Diagnostics: symptom -> likely cause -> action

Comparing epochs: calibrators, fringe finders and targets can change a lot between epochs, in flux density and in
structure (new components, moving or fading ones; one campaign's fringe finder went 0.8 -> 1.6 -> 3.5 -> 6 Jy in two
years). A change of one source is not by itself a calibration problem; a change that every source of an epoch shares,
by the same factor, is. Compare structure with the epoch's own model, not with another epoch's.

| Symptom | Likely cause | Action |
|---|---|---|
| No fringes to one station on any scan | station failure, wrong polarisation labels, clock error beyond the window | station feedback, widen the search window, check the autocorrelations |
| Fringes only in some subbands for a station | the station observed part of the band (e-MERLIN, a BBC down) | flag the missing subbands for it; don't count them as flagged |
| Long baselines never fringe on the phase calibrator, short ones do (signal falls with baseline length) | calibrator resolved: scatter broadening (similar for nearby calibrators) or intrinsic structure (source-specific) | sub-array fringe fit for the short-baseline antennas, flag inter-sub-array baselines; another calibrator if intrinsic |
| Phase jumps between subbands after the instrumental delay | instrumental phases changed (station reset), or the delay scan too short | solve on a scan near the jump, split in time |
| Delay/rate solutions scatter like noise | low S/N, wrong interval, weak calibrator | combine subbands, adjust the interval, raise the threshold, restrict windows |
| A station rejected for the instrumental calibration (low median fringe SNR), then 100% flagged, although it fringes strongly in some scans | it worked for part of the run only (e.g. an LBA station at SNR ~200 on the fringe finder for the first hours, nothing after); the median over the run hides the good hours | qualify an antenna on the scans where it is detected, not on its median; solve its instrumental delay on one of them; check the raw data with a wide delay-rate search before accepting "no usable signal" |
| A station fringes on the fringe finder but never on the phase calibrators | the calibrators are resolved on its (longest) baselines (e.g. a 9500 km LBA baseline against 1.7-2.1 mas Gaussians at 8 GHz) | flag it for the target (nothing can phase-reference it), but say "resolved calibrator", not "dead station" |
| A weak station detected in one hand only, at ~10% of the SNR its SEFD predicts, loses its instrumental delay | per-subband SNR on the single instrumental scan too low (e.g. SNR ~20 per scan on a 0.8 Jy calibrator, the other hand absent) | usually right to drop it; recovering it would need the subband offsets from several fringe-finder scans together |
| Images after amplitude self-cal have a beam far smaller than the array's resolution and an rms far below thermal | a station whose baselines see ~0 flux in the model (resolved calibrator) was amplitude-solved: its gain ran to ~0, its weights went up by 1/g^2 and its baselines dominate the image (seen: 0.76 x 0.29 mas beam, peak 98 mJy of a 1.4 Jy source, rms 3.8 uJy) | do not solve (or hold at their level) stations the model does not constrain; make sure the imaged data use the table that is exported |
| Every calibrator of one epoch brighter (or fainter) by the same factor than in the other epochs | most likely that epoch's a-priori flux scale (DPFU/Tsys): self-calibration levels stations against each other but never the epoch as a whole (seen: both phase calibrators of one LBA epoch x2.1, from two stations' DPFUs) | compare the stations' a-priori SEFDs between epochs and against the raw data first (next row); rescale an epoch on its calibrators only when no a-priori error explains it, since calibrators can also vary together |
| A station's a-priori SEFD (Tsys/DPFU) jumps between epochs of one campaign (x3 or more) | a DPFU typed wrong in the ANTAB: a slipped decimal point or a factor 10 (seen in LBA ANTAB files: 4.186 for 0.4186, 0.1 for 1.0) | solve the stations' SEFDs from the raw correlation coefficients of a calibrator (rho_ij = S V_ij / sqrt(SEFD_i SEFD_j), per-subband delay-rate peaks, the calibrator's model for V_ij), anchored on a station whose record is steady across epochs; fix the DPFU in the ANTAB (or GAIN_CURVE) and re-import |

| An antenna's solutions are noise on the phase calibrator but fine on the fringe finders | faint calibrator for that antenna | keep its high-S/N fringe-finder solutions; don't drop the antenna everywhere |
| A fringe-fit or bandpass table with every solution flagged | wrong scan/source choice, no data in the selection | never apply it; keep the previous table, re-plan the scans |
| The instrumental delay was solved on a weak source and the fringe fit later finds nothing | scan chosen by coverage before strength | re-choose the scan by source strength first |
| Inverse phase referencing: every solution fails | the target is not detected by the fringe fit (S/N too low) | normal phase referencing, or lower the S/N threshold towards 3 only if it recovers more baselines |
| Amplitudes of one station systematically off on calibrators | Tsys/gain-curve error, pointing | gain factor from a calibrator model (S17) |
| Raw amplitude drops that the Tsys does not follow | absorption the ground Tsys misses, or the Tsys is a constant SEFD | time-dependent amplitude self-cal on the calibrators; opacity correction at high frequency |
| Tsys wiggles absent from the raw data | Tsys measurement noise | smooth the Tsys over a long window |
| Gain curve near zero or negative over the observed elevations | bad polynomial, evaluated against the wrong variable (elevation vs zenith angle) | replace/refit over the observed range, re-check positivity |
| RR/LL amplitude offset for a station | sampler bias (DiFX), receiver problem | sampler correction, per-hand factor; a scalar bandpass must level the hands |
| One hand of a station several times weaker than the other in a fringe survey of the raw data, but RR = LL subband by subband | the survey combines the subbands before the instrumental delays are solved: one hand's subband phases decorrelate its band-combined fringe (seen: one hand 5x "weaker" band-combined, equal per subband) | judge a receptor per subband or after the instrumental delays; before calibration flag only a hand with no fringes at all (pipeline: dead-hands rule); confirm on raw data with a per-subband fringe search |
| Amplitude jumps between subbands for one antenna after the bandpass | per-subband gains not captured by Tsys | scalar bandpass (S12) or per-subband gscale |
| "Decorrelation" on the noisiest antenna only | noise estimated from channel differences (correlated channels) | estimate the noise from time differences |
| Distribution flagging removes a third of the best baselines | significance without an absolute threshold at high S/N | require absolute departures (jitter > 20%, bins > 10%) |
| Target images degrade after a calibrator scan was flagged | target scans next to the flagged calibrator scan kept (extrapolated phases) | flag the adjacent target scans for that antenna |
| Stripes / symmetric patterns in the image | residual antenna errors, bad baselines or time ranges | residual visibilities, flag, self-cal |
| Non-closing errors, dynamic range stuck | uncalibrated or averaged-over variable bandpass, correlator problem | better bandpass, closure phases per baseline |
| Target fuzzy, peak << integrated flux | phase-referencing decorrelation | shorter intervals, TEC corrections, check source, target self-cal if bright |
| Self-cal lowers peak and rms together | wrong model absorbed into the gains | back to the original data, simpler model, longer intervals |
| Amplitude gains drift in self-cal | model missing short-spacing flux | uv-range limits, mean gain constrained, include extended flux |
| Time-dependent amplitude self-cal: all stations shifted together | mean gain of each IF held at 1 while one station needs a large correction | float the mean scale; flag corrections > ~x5 from a station's median |
| Check source worse after transferring a calibrator's time curve | the per-scan curve carries the calibrator's structure | apply the time curve to the calibrator only |
| Target missing on the long baselines, or "no data in uv range" in difmap | map cell too coarse (difmap grids only within 1/(4 cell)) | cell <= beam/4.6 (search maps too) |
| difmap loses whole IFs | one flagged channel flags the IF average | load channel-averaged data |
| e-MERLIN 3C286 amplitudes off after the flux-scale step, mirrored structure | model image read with the wrong RA orientation | check CDELT signs when converting the model |
| e-MERLIN amplitudes moved by full-array self-cal | their amplitudes not held, or held with their phases | hold e-MERLIN amplitudes, solve their phases |
| Low amplitudes and scattered phases at scan starts | antenna still slewing | quack per antenna (S4) |
| A-priori flags remove hours of good data | wrong end time in the flag file | check the flag time ranges against the data |
| VLBA data unflagged despite a FLAG table in the FITS-IDI | the import did not apply it (or applied it untimed) | convert to time-ranged flag commands and apply |
| Check-source offset >~ a fraction of the beam | phase-referencing systematics | troposphere/ionosphere corrections, closer calibrator; report as systematic error |
| Target position moves steadily from epoch to epoch (same correlated positions, calibrators fixed), and the combined image peaks lower than every single epoch | proper motion of the target (seen: ~10 mas/yr over two years at 8 GHz, ~1 mas residuals to a linear fit) smears the multi-epoch image | fit the positions per epoch against time before combining; align the epochs (or image them apart) and report the motion, with systematics of ~1 mas |
| A weak target's quoted image peak lies far from the source (tens of beams) with SNR ~5 | the source is resolved at uniform/robust-0 weighting, and the brightest noise spike of a wide field wins | read the peak at the fitted position, or quote the natural-weighted image (pipeline: summary switches to the most sensitive robust below SNR 8) |
