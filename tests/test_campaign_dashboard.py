"""The campaign pages (vlbipy.campaign_dashboard) on a synthetic three-epoch campaign written to disk."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from vlbipy import campaign_dashboard as cd

RA0, DEC0 = 211.31, -61.3        # target, correlated position (deg)
PC = (206.70, -60.41)            # phase calibrator
CELL_MAS = 0.2
NPIX = 256
BEAM = (4.0, 2.0, 0.0)           # mas, mas, deg
EPOCHS = [("e1a", 58930.0, 1.0), ("e1b", 59295.25, 0.8), ("e1c", 59660.5, None)]   # code, MJD, target mJy
MU_EAST = 10.0                   # target motion (mas/yr)


def _write_image(path, ra0, dec0, flux, east, north, noise=2e-5, seed=0):
    from astropy.io import fits
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:NPIX, 0:NPIX]
    centre = NPIX / 2
    # East is towards lower pixel x (CDELT1 < 0).
    xs, ys = centre - east / CELL_MAS, centre + north / CELL_MAS
    sx = BEAM[1] / CELL_MAS / 2.3548
    sy = BEAM[0] / CELL_MAS / 2.3548
    data = flux * np.exp(-0.5 * (((x - xs) / sx) ** 2 + ((y - ys) / sy) ** 2)) + rng.normal(0, noise, (NPIX, NPIX))
    header = fits.Header()
    header.update(CTYPE1="RA---SIN", CTYPE2="DEC--SIN", CRVAL1=ra0, CRVAL2=dec0, CRPIX1=centre + 1, CRPIX2=centre + 1,
                  CDELT1=-CELL_MAS / 3.6e6, CDELT2=CELL_MAS / 3.6e6, CUNIT1="deg", CUNIT2="deg",
                  BMAJ=BEAM[0] / 3.6e6, BMIN=BEAM[1] / 3.6e6, BPA=BEAM[2], BUNIT="JY/BEAM")
    fits.PrimaryHDU(data.astype(np.float32), header).writeto(path, overwrite=True)


def _search(flux, ra, dec, noise=2e-5, detected=True):
    model = {"components": [{"flux": flux, "x": 0.0, "y": 0.0, "major": 1.0}] if detected else [],
             "errors": [{"flux": 0.05 * flux}] if detected else [],
             "positions": [{"ra": "hh:mm:ss", "dec": "dd:mm:ss", "ra_deg": ra, "dec_deg": dec,
                            "ra_err_mas": 0.1, "dec_err_mas": 0.1}] if detected else []}
    return {"search": {"detected": detected},
            "images": {f"{r:.1f}": {"robust": r, "rms": noise, "model_flux": flux if detected else 0.0, "model": model}
                       for r in (-2.0, 0.0, 2.0)}}


@pytest.fixture
def campaign(tmp_path):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astropy.time import Time
    epochs = []
    first_year = Time(EPOCHS[0][1], format="mjd").decimalyear
    for index, (code, mjd, target_mjy) in enumerate(EPOCHS):
        work = tmp_path / code
        (work / "html").mkdir(parents=True)
        (work / "images").mkdir()
        (work / "plots" / "calibrated").mkdir(parents=True)
        (work / "html" / "dashboard.json").write_text(json.dumps({
            "observation": {"date": f"epoch {index}", "mjd_start": mjd - 0.25, "mjd_end": mjd + 0.25},
            "sources": [{"name": "TGT", "type": "target", "ra_deg": RA0, "dec_deg": DEC0},
                        {"name": "PC", "type": "phasecal", "ra_deg": PC[0], "dec_deg": PC[1]}]}))
        east = MU_EAST * (Time(mjd, format="mjd").decimalyear - first_year)
        moved = SkyCoord(RA0 * u.deg, DEC0 * u.deg).spherical_offsets_by(east * u.mas, 0 * u.mas)
        for robust in (-2.0, 0.0, 2.0):
            _write_image(work / "images" / f"{code}_target_TGT.robust{robust:g}.fits", RA0, DEC0,
                         (target_mjy or 0.0) * 1e-3, east, 0.0, seed=index)
            _write_image(work / "images" / f"{code}_pcal_PC.robust{robust:g}.fits", PC[0], PC[1], 1.0, 0.0, 0.0,
                         noise=1e-3, seed=index)
        (work / "images" / f"{code}_target_TGT.search.json").write_text(json.dumps(
            _search((target_mjy or 0.0) * 1e-3, moved.ra.deg, moved.dec.deg, detected=target_mjy is not None)))
        (work / "images" / f"{code}_pcal_PC.search.json").write_text(json.dumps(_search(1.0, PC[0], PC[1], noise=1e-3)))
        (work / "plots" / "calibrated" / f"{code}.final.radplot.PC.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        epochs.append(cd.load_epoch(code, work))
    return tmp_path / "combined", epochs


def test_fit_motion_recovers_a_straight_line_and_needs_three_points():
    fit = cd.fit_motion([2020.0, 2021.0, 2022.0], [-1.0, -11.0, -21.0], [0.5, 0.5, 0.5])
    assert fit["mu"] == pytest.approx(-10.0) and fit["rms"] == pytest.approx(0.0, abs=1e-9)
    assert cd.fit_motion([2020.0, 2021.0], [0.0, 1.0], [1.0, 1.0]) is None


def test_beam_projection_along_the_axes():
    assert cd.beam_projection((4.0, 2.0, 0.0)) == pytest.approx((2.0, 4.0))      # major axis north-south
    assert cd.beam_projection((4.0, 2.0, 90.0)) == pytest.approx((4.0, 2.0))     # major axis east-west


def test_epoch_colours_follow_time_on_a_sequential_map(campaign):
    _, epochs = campaign
    colours = cd._epoch_colours(epochs)
    assert colours["e1a"] == "#440154"                           # viridis starts dark: the first epoch
    assert len(set(colours.values())) == 3


def test_campaign_pages_show_every_epoch_and_fit_the_motion(campaign):
    root, epochs = campaign
    index = cd.build_campaign_dashboard("e1", root, epochs)
    html = root / "html"
    assert index == html / "index.html"
    for stem, _ in cd.CAMPAIGN_PAGES:
        assert (html / f"{stem}.html").is_file()
    images = (html / "index.html").read_text()
    assert images.count('class="erow"') >= 6                     # 3 epochs x 2 sources
    assert (html / "img" / "TGT" / "e1b.robust0.png").is_file()
    data = cd.collect_campaign("e1", root, epochs)

    # Astrometry: the target moves 10 mas/yr east; error bars are beam / 2 SNR along each axis.
    points = cd.astrometry_points(data, "TGT")
    assert [p["code"] for p in points] == ["e1a", "e1b"]         # e1c: not detected
    years = [p["year"] for p in points]
    assert points[1]["east"] - points[0]["east"] == pytest.approx(MU_EAST * (years[1] - years[0]), abs=0.05)
    width_e, width_n = cd.beam_projection(BEAM)
    assert points[0]["east_err"] == pytest.approx(width_e / (2 * points[0]["snr"]))
    assert points[0]["north_err"] == pytest.approx(width_n / (2 * points[0]["snr"]))
    assert 40 < points[0]["snr"] < 60                            # 1 mJy over 20 uJy
    astrometry = (html / "astrometry.html").read_text()
    assert "Fewer than three epochs" in astrometry                # two detections of the target
    assert "Linear fit over 3 epochs" in astrometry               # the phase calibrator

    # Light curves: a 5 sigma upper limit where the target was not detected, 10% systematics in quadrature.
    curve = {p["code"]: p for p in cd.lightcurve_points(data, "TGT")}
    assert curve["e1c"]["limit"] == pytest.approx(5 * 2e-5)
    assert curve["e1a"]["error"] == pytest.approx(math.hypot(0.05e-3, 0.1e-3))
    assert "&lt; " in (html / "lightcurves.html").read_text()

    calibration = (html / "calibration.html").read_text()
    assert "e1a.final.radplot.PC.png" in calibration and "no plot" in calibration


def test_a_single_epoch_has_no_campaign_pages(campaign):
    root, epochs = campaign
    assert cd.build_campaign_dashboard("e1", root, epochs[:1]) is None
