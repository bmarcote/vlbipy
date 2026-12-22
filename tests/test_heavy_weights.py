"""Data of nothing must not weigh more than all the rest: the reweighting and the loading refuse it."""
from types import SimpleNamespace

import numpy as np

from vlbipy.backends import difmap
from vlbipy.solvers.statwt import outlying_weights


def test_a_weight_far_above_its_group_is_outlying():
    rng = np.random.default_rng(1)
    groups = np.repeat([0, 1, 2], 20)
    weight = np.repeat([[1.0, 2.0], [500.0, 300.0], [7.0, 7.0]], 20, axis=0) * rng.uniform(0.2, 5.0, (60, 2))
    weight[3, 0] = 4e3                                          # 1000 times group 0, normal for group 1
    weight[50, 1] = 0.0
    found = outlying_weights(weight, groups)
    assert np.argwhere(found).tolist() == [[3, 0]]
    order = rng.permutation(60)
    assert np.array_equal(outlying_weights(weight[order], groups[order]), found[order])
    assert not outlying_weights(np.zeros((4, 2)), np.zeros(4, int)).any()


def test_loading_flags_the_one_sample_and_says_which():
    time = np.repeat(np.arange(10) * 10.0, 3)
    ant1, ant2 = np.tile([0, 0, 1], 10), np.tile([1, 2, 2], 10)
    weight = np.tile([[1.0, 10.0], [100.0, 1.0], [5.0, 5.0]], (10, 1))
    weight[4, 1] = 4e3                                          # A-C, second integration, IF 1
    calls = []
    obs = SimpleNamespace(antennas=["A", "B", "C"], source="S", flag=lambda **k: calls.append(k),
                          _core=SimpleNamespace(stream_vis=lambda: (weight + 0j, weight),
                                                rows=lambda: (time, ant1, ant2, 0, 0, 0)))
    assert difmap._flag_heavy_samples(obs) == 1
    assert calls[0]["baseline"] == ("A", "C") and calls[0]["if_index"] == 1
    assert calls[0]["tmin"] < 10.0 < calls[0]["tmax"]
    assert difmap._flag_heavy_samples(SimpleNamespace()) == 0
