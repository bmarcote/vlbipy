# European VLBI Network (EVN)

## Overview

The **European VLBI Network (EVN)** is the world's most sensitive VLBI array. It is a distributed network of radio telescopes across Europe, Asia, and Africa that combines signals from up to ~20 stations to achieve angular resolutions of a few milliarcseconds at centimetre wavelengths. The EVN observes at frequencies from 1.4 GHz (L-band) to 43 GHz (Q-band), with some stations capable of millimetre-VLBI observations at 86 GHz.

The EVN operates in **session mode**, with three regular observing sessions per year (typically February/March, May/June, and October/November), plus ad-hoc e-VLBI runs using real-time data transfer over high-speed networks.

## Stations

The EVN comprises telescopes from multiple countries and institutions. Some of the primary stations include:

| Code | Station | Country | Diameter | Notes |
| --- | --- | --- | --- | --- |
| **EF** | Effelsberg | Germany | 100 m | MPIfR; one of the world's largest fully steerable dishes |
| **JB** | Jodrell Bank (Lovell) | UK | 76 m | University of Manchester |
| **WB** | Westerbork | Netherlands | 25 m (phased array) | ASTRON; single dish or phased array of 14×25 m |
| **MC** | Medicina | Italy | 32 m | INAF |
| **NT** | Noto | Italy | 32 m | INAF |
| **TR** | Toruń | Poland | 32 m | Nicolaus Copernicus University |
| **YS** | Yebes | Spain | 40 m | IGN; excellent high-frequency performance |
| **O8** | Onsala (20 m) | Sweden | 20 m | Chalmers University |
| **SR** | Sardinia | Italy | 64 m | INAF; one of the newest EVN stations |
| **UR** | Urumqi | China | 25 m | XAO, Chinese Academy of Sciences |
| **SH** | Shanghai (Sheshan) | China | 25 m | SHAO, Chinese Academy of Sciences |
| **HH** | Hartebeesthoek | South Africa | 26 m | HartRAO |
| **IR** | Irbene | Latvia | 32 m | VIRAC |
| **GB** | Green Bank | USA | 100 m | GBO; guest station for transatlantic baselines |

## Correlator

EVN data is correlated at the **Joint Institute for VLBI ERIC (JIVE)** in Dwingeloo, the Netherlands, using the **SFXC** software correlator[^1]. The correlator produces FITS-IDI output files.

[^1]: Keimpema, A., et al. (2015). "The SFXC software correlator for very long baseline interferometry: algorithms and implementation." *Experimental Astronomy*, 39, 259–279. [doi:10.1007/s10686-015-9446-1](https://doi.org/10.1007/s10686-015-9446-1)

## Data Format and Archive

EVN data products are distributed through the **JIVE archive** at [http://archive.jive.nl/](http://archive.jive.nl/). For each experiment, the archive provides:

- **FITS-IDI files**: The correlated visibility data, typically split into multiple files numbered `<project>_1_1.IDI1`, `<project>_1_1.IDI2`, etc.
- **ANTAB file** (`<project>.antab`): Contains system temperature (Tsys) measurements and gain curve polynomials for each antenna. The `dask-ms` backend loads it into the measurement set after the import; the CASA backend needs it in the FITS-IDI files before.
- **Flag file** (`<project>.uvflg`): A-priori flags in AIPS UVFLG format, marking known bad data (antenna slewing, known RFI, equipment failures).

Protected experiments (those with proprietary periods) require username/password authentication: give `--username`/`--password` to any `vlbipy` subcommand (`run` downloads the data when it is not on disk), or set `[import] username` and `password` in the configuration.

## vlbipy EVN Workflow

The `EvnHandler` class in vlbipy handles all EVN-specific steps:

1. **Download**: Automatically fetches FITS-IDI, ANTAB, and uvflg files from the JIVE archive given a project code and observing date.
2. **ANTAB**: with the `dask-ms` backend the Tsys and gain curves are written into the `SYSCAL` and `GAIN_CURVE` tables of the imported measurement set, in place, and the FITS-IDI files are never modified. With the CASA backend they are appended to the first FITS-IDI file. `FT` multiplies the Tsys in both.
3. **Flag conversion**: Converts AIPS-format `.uvflg` flags to CASA `flagdata` commands when using the CASA backend.

### Several phase centres

An experiment can be correlated several times, with a different position in the primary beam each time. The archive
has then one series of files per correlator pass (`<project>_1_1.IDI*`, `<project>_2_1.IDI*`, ...), and every pass
repeats the calibrators. A visibility is never twice in one measurement set, with either backend.

**`dask-ms`** recognises the repeated data from the visibilities (same time, baseline and subband in two passes), not
from the file names:

- each visibility is imported once, however many passes have it. Passes that disagree on the repeated visibilities
  (pulsar gates, different correlator settings) are reported: give the files of one of them in `[import] files`;
- `<code>.mms` holds the calibrators and one source per pointing: the declared target, else the first in
  the files. Every other phase centre is written to `<code>_target_<source>.mms`, with its position and separation in
  `.phase_centres.json`. A source declared as a calibrator stays in `<code>.mms` (in-beam calibrators);
- when the calibration is final, each of those sets takes the flags, the weights and every calibration table of the
  target, self-calibration included. Nothing is solved or flagged again. It is then averaged and split to
  `calibrated_data/<code>_target_<source>.ms` and imaged like the target, and again whenever the target's calibration
  changes. `obs.export.phase_centres()` does it by hand.

**`casa`**: `importfitsidi` imports whole files, so every pass gets a measurement set of its own, with its copy of the
calibrators: `<code>.mms` is the pass of the declared target (else the first one), the others are named after their files
(`<code>_2_1.mms`, ...). The passes are imported at the same time, in a process each, when the disk has room
for all of them (about four times the size of the FITS-IDI files), else one after the other. Passes that were not observed at
the same time are parts of one observation and stay together. The Tsys and gain curves of the `.antab` go into the first FITS-IDI file of each pass. Only `<code>.mms` is
calibrated; then `applycal` gives each phase centre the tables of the target, its flags and weights are copied, and it is split
and imaged in the same way. An in-beam calibrator of another pass cannot be used (it is in another set): use `dask-ms`.

The flux densities away from the pointing centre are **not** corrected for the primary beams of the antennas yet
(the log says so for every phase centre). The epochs of a campaign image their phase centres but do not combine them,
and data of several frequency bands (S/X) do not calibrate them. A measurement set imported by an older version, with all
the passes together, is reported: import it again (`vlbipy import --force`).

### Reference antenna priority

The default reference antenna priority for EVN is:

```text
EF, YS, O8, GB, JB, SR, MC, TR, WB, NT, UR
```

Effelsberg is preferred as the reference antenna due to its large collecting area and stable performance.

## References

- EVN homepage: [https://www.evlbi.org/](https://www.evlbi.org/)
- EVN Data Analysis Guide: [https://www.evlbi.org/evn-data-analysis-guide](https://www.evlbi.org/evn-data-analysis-guide)
- JIVE archive: [http://archive.jive.nl/](http://archive.jive.nl/)
- EVN Status Table (station capabilities): [https://www.evlbi.org/evn-status-table](https://www.evlbi.org/evn-status-table)
- Keimpema, A., et al. (2015). "The SFXC software correlator." *Exp. Astron.*, 39, 259. [doi:10.1007/s10686-015-9446-1](https://doi.org/10.1007/s10686-015-9446-1)
