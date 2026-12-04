"""Windowed CLEAN and the calibrators' imaging method ([imaging].calibrator_method), without difmap."""
from __future__ import annotations

import numpy as np

from vlbipy.backends import difmap


class CleanObservation:
    """A residual map of point sources on Gaussian noise; ``clean`` takes ``gain`` of the peak inside the windows."""

    def __init__(self, sources, n=128, cell=0.5, noise=0.01, seed=1):
        rng = np.random.default_rng(seed)
        self.n, self.cell = n, cell
        self.dmap = rng.normal(0.0, noise, (n, n))
        for east, north, flux in sources:
            iy, ix = self._pixel(east, north)
            self.dmap[iy, ix] += flux
        self.noise, self.windows, self.model = noise, [], []
        self.estimated_beam = (2.0, 2.0, 0.0)

    def _pixel(self, east, north):
        return int(round(north / self.cell + self.n / 2)), int(round(east / self.cell + self.n / 2))

    @property
    def extent(self):
        half = self.n / 2 * self.cell
        return (half, -half, -half, half)

    @property
    def valid_slice(self):
        return slice(self.n // 4, 3 * self.n // 4), slice(self.n // 4, 3 * self.n // 4)

    def imstat(self):
        return {"rms": self.noise}

    def add_window(self, xmin, xmax, ymin, ymax):
        self.windows.append((xmin, xmax, ymin, ymax))

    def copy(self):
        other = CleanObservation([], self.n, self.cell, self.noise)
        other.dmap, other.windows, other.model = self.dmap.copy(), list(self.windows), list(self.model)
        return other

    def clean(self, niter, gain, cutoff=0.0, quiet=True, verbose=False):
        """Högbom inside the windows, stopping at ``cutoff`` as difmap does; the summary difmapy returns."""
        _, east, north = difmap._map_axes(self)
        mask = difmap._window_mask(self.windows, east, north)
        done = 0
        for _ in range(int(niter)):
            work = np.where(mask, np.abs(self.dmap), -np.inf)
            iy, ix = np.unravel_index(int(np.argmax(work)), work.shape)
            if abs(self.dmap[iy, ix]) < cutoff:
                break
            step = gain * self.dmap[iy, ix]
            self.dmap[iy, ix] -= step
            self.model.append({"flux": step, "x": east[ix], "y": north[iy]})
            done += 1
        return None if quiet else {"niter": done, "residual_rms": self.noise}


def test_windows_open_on_the_emission_and_clean_stops_at_the_threshold():
    """A bright core and a fainter feature 12 mas away each get a window; nothing opens on the noise."""
    obs = CleanObservation([(0.0, 0.0, 1.0), (-12.0, -8.0, 0.2)])
    obs, info = difmap.windowed_clean(obs, threshold_sigma=3.0, window_sigma=5.0, gain=0.1, niter=4000, batch=50)
    assert info["windows"] == 2 and len(obs.windows) == 2
    assert info["stopped"].startswith("residual peak in the windows below 3")
    flux = sum(c["flux"] for c in obs.model)
    assert 1.2 - 2 * 3.0 * 0.01 - 0.01 < flux <= 1.2 + 0.01   # each source keeps at most 3 sigma of residual
    # Every component lies in the 3-beam (6 mas) box around one of the two sources.
    for c in obs.model:
        assert any(abs(c["x"] - x) <= 3.0 and abs(c["y"] - y) <= 3.0 for x, y in ((0.0, 0.0), (-12.0, -8.0)))


def test_noise_alone_opens_no_window_and_cleans_nothing():
    obs = CleanObservation([])
    obs, info = difmap.windowed_clean(obs, threshold_sigma=3.0, window_sigma=6.0, gain=0.1, niter=1000)
    assert info["windows"] == 0 and info["ncomponents"] == 0 and info["stopped"].startswith("no residual peak")


def test_windows_carried_in_are_cleaned_first():
    """The windows of a calibrator's hybrid mapping are those of its images."""
    obs = CleanObservation([(5.0, 5.0, 0.5)])
    obs.add_window(3.0, 7.0, 3.0, 7.0)
    obs, info = difmap.windowed_clean(obs, threshold_sigma=3.0, window_sigma=5.0, gain=0.1, niter=1000, batch=20)
    assert info["windows"] == 1 and abs(sum(c["flux"] for c in obs.model) - 0.5) < 0.05


def test_calibrators_take_their_own_imaging_method():
    cfg = {"method": "modelfit", "calibrator_method": "clean"}
    assert difmap.imaging_settings(cfg)["method"] == "modelfit"
    assert difmap.imaging_settings(cfg, "calibrator")["method"] == "clean"
    assert difmap.source_imaging_settings(cfg, {"PC", "FF"}, "PC")["method"] == "clean"
    assert difmap.source_imaging_settings(cfg, {"PC", "FF"}, "TGT")["method"] == "modelfit"
    # Unset: every source takes [imaging].method, as before.
    assert difmap.imaging_settings({"method": "modelfit"}, "calibrator")["method"] == "modelfit"
    assert difmap.imaging_settings({"method": "clean", "calibrator_method": ""}, "calibrator")["method"] == "clean"
