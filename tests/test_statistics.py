

def test_find_flat_range_min_relative_drop_keeps_a_gentle_rolloff():
    """RM015 TR: the median bandpass is so precise that 6 MAD sigmas is a 6% drop; the -3 dB floor keeps the droop."""
    import numpy as np

    from vlbipy.statistics import find_flat_range

    rng = np.random.default_rng(1)
    profile = 1.0 + 0.005 * rng.standard_normal(64)
    profile[:6] = [np.nan, np.nan, np.nan, 0.03, 0.21, 0.54]
    profile[46:61] = np.linspace(0.97, 0.09, 15)        # gentle droop, then the steep fall
    profile[61:] = np.nan
    first, last = find_flat_range(profile, threshold=6.0, max_edge_fraction=0.25)
    assert first == 6 and last <= 47                      # sigma test alone: the whole droop goes
    first, last = find_flat_range(profile, threshold=6.0, max_edge_fraction=0.25, min_relative_drop=0.3)
    assert first == 6
    expected = max(i for i in range(32, 64) if np.isfinite(profile[i]) and profile[i] >= 0.7 * np.median(profile[16:48]))
    assert last == expected                               # kept down to 70% of the interior
    assert last > 47
