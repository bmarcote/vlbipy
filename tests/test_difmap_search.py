"""Tests for the wide-field target search of vlbipy.backends.difmap (no difmapy needed: a stub observation)."""
from __future__ import annotations

import numpy as np

from vlbipy.backends import difmap


class StubObservation:
    """Just enough of a difmapy Observation for ``find_peak``: a point source in noise."""

    def __init__(self, x_mas: float, y_mas: float, flux: float, noise: float = 1.0, resolution: float = 3.0):
        self.x, self.y, self.flux, self.noise, self.resolution = x_mas, y_mas, flux, noise, resolution

    def estimated_resolution(self) -> float:
        return self.resolution

    def clrmod(self):
        pass

    def uvweight(self, robust=None):
        pass

    def mapsize(self, npix, cell):
        self.npix, self.cell = int(npix), float(cell)

    def invert(self, verbose=True):
        n = self.npix
        yy, xx = np.mgrid[:n, :n]
        self.dbeam = np.exp(-((xx - n // 2) ** 2 + (yy - n // 2) ** 2) / 8.0)
        iy, ix = int(round(self.y / self.cell)) + n // 2, int(round(self.x / self.cell)) + n // 2
        rng = np.random.default_rng(1)
        self.dmap = rng.normal(0.0, self.noise, (n, n)) + self.flux * np.roll(self.dbeam, (iy - n // 2, ix - n // 2), (0, 1))

    @property
    def valid_slice(self):
        n = self.npix
        return slice(n // 4, n - n // 4), slice(n // 4, n - n // 4)

    def peak_offset(self):
        sub = self.dmap[self.valid_slice]
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        iy, ix = iy + self.npix // 4, ix + self.npix // 4
        return ((ix - self.npix / 2) * self.cell, (iy - self.npix / 2) * self.cell), float(self.dmap[iy, ix])

    def noise_stats(self, image=None):
        return {"rms": float(np.std(image))}


def test_find_peak_locates_an_offset_source():
    result = difmap.find_peak(StubObservation(60.0, -40.0, flux=50.0), fov_mas=400.0, threshold_sigma=10.0)
    assert result["detected"]
    assert abs(result["x"] - 60.0) <= result["cell_mas"] and abs(result["y"] + 40.0) <= result["cell_mas"]
    assert result["npix"] % 4 == 0 and result["npix"] * result["cell_mas"] >= 800.0


def test_find_peak_does_not_detect_noise():
    result = difmap.find_peak(StubObservation(0.0, 0.0, flux=0.0), fov_mas=400.0, threshold_sigma=10.0)
    assert not result["detected"] and result["snr"] < 10.0


def test_find_peak_noise_excludes_the_sidelobes_of_the_source():
    # The rms must stay at the noise level (1.0) however bright the source is.
    result = difmap.find_peak(StubObservation(20.0, 20.0, flux=1000.0), fov_mas=400.0)
    assert 0.8 < result["rms"] < 1.2


class LocatableObservation(StubObservation):
    """Adds what ``locate_source`` needs on top of the search stub: a beam, a source name and a shift log."""

    source = "TEST"
    estimated_beam = (4.0, 2.0, 0.0)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shifts = []

    def shift(self, east, north):
        self.shifts.append((east, north))

    def auto_mapsize(self):
        pass


def test_locate_source_keeps_the_centre_for_a_nearby_source():
    obs = LocatableObservation(12.0, -9.0, flux=50.0)          # 15 mas = 3.75 beams of 4 mas
    search, shift = difmap.locate_source(obs, "", search_fov_mas=400.0, recentre_min_beams=10.0)
    assert search["detected"] and not search["recentred"]
    assert shift == (0.0, 0.0) and obs.shifts == []


def test_locate_source_recentres_a_distant_source():
    obs = LocatableObservation(60.0, -45.0, flux=50.0)         # 75 mas = 18.75 beams
    search, shift = difmap.locate_source(obs, "", search_fov_mas=400.0, recentre_min_beams=10.0)
    assert search["recentred"] and search["offset_beams"] > 10.0
    assert obs.shifts == [(-shift[0], -shift[1])]


def test_locate_source_never_recentres_on_noise():
    obs = LocatableObservation(0.0, 0.0, flux=0.0)
    search, shift = difmap.locate_source(obs, "", search_fov_mas=400.0)
    assert not search["detected"] and shift == (0.0, 0.0) and obs.shifts == []


class OneBaselineObservation(StubObservation):
    """All the data on baselines near the longest one (RSM06B: EF-WB only). difmap grids only |u|, |v| below
    1/(4 cell) x (1 - 8/npix) and fails with no data when nothing is left (difmap-core ``uv_limits``)."""

    def invert(self, verbose=True):
        if 1.0 / (4.0 * self.cell) * (1.0 - 8.0 / self.npix) < 1.0 / self.resolution:
            raise RuntimeError("no data with the current selection/uv range")
        super().invert(verbose)


def test_the_search_map_keeps_the_longest_baseline():
    result = difmap.find_peak(OneBaselineObservation(0.0, 0.0, flux=50.0, resolution=228.0), fov_mas=1000.0)
    assert result["npix"] == 64 and result["detected"]


def test_a_recentred_image_keeps_the_sky_position_of_its_pixels(tmp_path):
    """difmapy puts CRPIX on the original phase centre after a shift; recording the shift must not move CRVAL
    too (V589C: the re-centred target came out labelled twice as far from the phase centre)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    cell_mas, n, east, north = 0.1, 256, -5.0, 3.0                 # source 5 mas west, 3 mas north
    header = fits.Header()
    header.update({"CTYPE1": "RA---SIN", "CRVAL1": 211.31, "CDELT1": -cell_mas / 3.6e6,
                   "CRPIX1": n / 2.0 + east / cell_mas,          # difmapy: nx/2 - total_shift_east / cell
                   "CTYPE2": "DEC--SIN", "CRVAL2": -61.3, "CDELT2": cell_mas / 3.6e6,
                   "CRPIX2": n / 2.0 + 1.0 - north / cell_mas})
    path = tmp_path / "image.fits"
    fits.PrimaryHDU(np.zeros((n, n), np.float32), header).writeto(path)
    difmap._record_shift(str(path), east, north)
    written = fits.getheader(path)
    assert (written["CRVAL1"], written["CRVAL2"]) == (211.31, -61.3)
    centre = WCS(written).pixel_to_world(n / 2.0 - 1.0, n / 2.0)    # 0-based map centre: where the source is
    origin = WCS(written).pixel_to_world(written["CRPIX1"] - 1.0, written["CRPIX2"] - 1.0)
    d_east, d_north = origin.spherical_offsets_to(centre)
    assert abs(d_east.to_value("mas") - east) < 0.01 and abs(d_north.to_value("mas") - north) < 0.01
    assert "phase centre moved" in str(written["HISTORY"])
