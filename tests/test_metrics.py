import numpy as np
from sklearn.metrics import f1_score

from negsent.metrics import bootstrap_differences, macro_f1, paired_bootstrap

rng = np.random.default_rng(1)
y = rng.integers(0, 2, 120)
base = np.where(rng.random(120) < .70, y, 1 - y)
new = np.where(rng.random(120) < .85, y, 1 - y)


def test_macro_f1_matches_scikit_learn():
    assert np.isclose(macro_f1(y, base), f1_score(y, base, average="macro"))
    assert macro_f1([1, 1], [1, 1]) == .5      # no negatives at all: that class scores 0


def test_same_model_has_zero_difference():
    r = paired_bootstrap(y, base, base)
    assert r["difference"] == 0 and r["ci95"] == [0, 0]


def test_swapping_models_flips_the_sign():
    assert np.isclose(paired_bootstrap(y, base, new)["difference"], -paired_bootstrap(y, new, base)["difference"])


def test_fast_bootstrap_agrees_with_a_plain_loop():
    loop = []
    for _ in range(4000):
        i = rng.integers(0, 120, 120)
        loop.append(f1_score(y[i], new[i], average="macro") - f1_score(y[i], base[i], average="macro"))
    fast = bootstrap_differences(y, base, new)
    assert abs(np.mean(loop) - fast.mean()) < .005
    assert np.allclose(np.percentile(loop, [2.5, 97.5]), np.percentile(fast, [2.5, 97.5]), atol=.015)
