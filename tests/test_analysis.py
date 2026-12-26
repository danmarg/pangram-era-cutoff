import numpy as np
import pytest
from scipy.stats import norm

from era_cutoff.analysis import calibrate_threshold, did_effect, fpr_at

N = 10_500


def make(delta_A=0.0, delta_B=0.0, rho=0.5, seed=0, sd_A=1.0, sd_B=1.0):
    """Paired A/B log-odds scores. Old/calibration ~ N(0,1) scaled; new is shifted by delta (in raw units)."""
    rng = np.random.default_rng(seed)

    def draw(shift_a, shift_b):
        shared = rng.normal(size=N)  # per-paper latent; correlates A and B on the same paper
        a = np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.normal(size=N)
        b = np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.normal(size=N)
        return {"A": a * sd_A + shift_a, "B": b * sd_B + shift_b}

    return draw(0, 0), draw(0, 0), draw(delta_A, delta_B)  # cal, old, new


def test_threshold_has_no_floor_and_hits_target():
    s = np.random.default_rng(1).normal(-4.0, 1.0, N)          # every score far below log-odds 0 (p = 0.5)
    for target in (0.01, 0.001):
        t = calibrate_threshold(s, target)
        assert t < 0                                            # upstream would have returned >= 0.5 (log-odds 0)
        assert fpr_at(s, t) <= target + 1e-12
        assert fpr_at(s, t) >= target - 2.0 / N                 # tight, not conservative


def test_known_effect_is_recovered():
    cal, old, new = make(delta_A=0.5, delta_B=0.0, seed=3)
    r = did_effect(cal, old, new, fpr=0.01, n_boot=300, seed=1)
    true_fpr = (1 - norm.cdf(norm.ppf(0.99) - 0.5)) - 0.01
    est, lo, hi = r["effect"]["fpr"]
    assert lo < true_fpr < hi and abs(est - true_fpr) < 0.006
    est, lo, hi = r["effect"]["logodds"]
    assert lo < 0.5 < hi and lo > 0                              # SD of the calibration scores is ~1


def test_no_effect_ci_covers_zero():
    cal, old, new = make(0.0, 0.0, seed=4)
    r = did_effect(cal, old, new, fpr=0.01, n_boot=300, seed=1)
    for k in ("fpr", "logodds"):
        est, lo, hi = r["effect"][k]
        assert lo < 0 < hi


def test_common_shift_is_not_an_effect():
    # both models rise by the same amount on new text: harder text, not a cutoff effect
    cal, old, new = make(delta_A=0.5, delta_B=0.5, seed=5)
    r = did_effect(cal, old, new, fpr=0.01, n_boot=300, seed=1)
    for k in ("fpr", "logodds"):
        est, lo, hi = r["effect"][k]
        assert lo < 0 < hi


def test_logodds_effect_standardised_by_each_models_calibration_sd():
    # B's raw scale is 3x A's. The same z-shift in both must give ~zero standardised effect.
    cal, old, new = make(delta_A=0.5, delta_B=1.5, seed=6, sd_A=1.0, sd_B=3.0)
    r = did_effect(cal, old, new, fpr=0.01, n_boot=300, seed=1)
    est, lo, hi = r["effect"]["logodds"]
    assert lo < 0 < hi and abs(est) < 0.05


def test_negative_effect_when_B_is_the_one_that_rises():
    cal, old, new = make(delta_A=0.0, delta_B=0.5, seed=7)
    est, lo, hi = did_effect(cal, old, new, n_boot=300, seed=1)["effect"]["fpr"]
    assert hi < 0


def test_pairing_is_kept_in_the_bootstrap():
    cal, old, new = make(0.3, 0.0, rho=0.95, seed=8)
    paired = did_effect(cal, old, new, n_boot=300, seed=1)["effect"]["logodds"]
    rng = np.random.default_rng(0)                              # break the pairing by shuffling B within each set
    unp = lambda d: {"A": d["A"], "B": rng.permutation(d["B"])}
    broken = did_effect(unp(cal), unp(old), unp(new), n_boot=300, seed=1)["effect"]["logodds"]
    assert (paired[2] - paired[1]) < 0.7 * (broken[2] - broken[1])


def test_unpaired_lengths_rejected():
    cal, old, new = make()
    old["B"] = old["B"][:-1]
    with pytest.raises(AssertionError):
        did_effect(cal, old, new, n_boot=5)


def test_did_by_year_recovers_trend_and_null():
    from era_cutoff.analysis import did_by_year
    rng = np.random.default_rng(3)
    n = 4000
    def s(shift_a):
        return {"A": rng.normal(0, 1, n) + shift_a, "B": rng.normal(0, 1, n)}
    cal, old = s(0), s(0)
    trend = did_by_year(cal, old, {2018: s(0.0), 2019: s(0.15), 2020: s(0.3), 2021: s(0.45)}, n_boot=200)
    lo, hi = trend["logodds"]["slope"][1:]
    assert lo > 0.05 and hi < 0.25                       # true slope 0.15 per year
    null = did_by_year(cal, old, {y: s(0) for y in (2018, 2019, 2020, 2021)}, n_boot=200)
    assert null["logodds"]["slope"][1] < 0 < null["logodds"]["slope"][2]


def test_did_by_year_fpr_effect_and_null():
    """FPR branch (the one that drives verdicts): planted tail effect in A only is recovered; no effect gives an interval around 0."""
    from era_cutoff.analysis import did_by_year
    rng = np.random.default_rng(5)
    n = 20000
    def s(extra_a=0.0):
        a = rng.normal(0, 1, n); b = rng.normal(0, 1, n)
        a[: int(extra_a * n)] += 3.0                    # a fraction of A's papers become clearly more AI-like
        return {"A": a, "B": b}
    cal, old = s(), s()
    plant = did_by_year(cal, old, {2018: s(0.0), 2021: s(0.01)}, fpr=0.01, n_boot=300)["fpr"]
    est, lo, hi = plant["by_year"][2021]
    assert lo > 0 and 0.003 < est < 0.02 and plant["by_year"][2018][1] < 0 < plant["by_year"][2018][2]
    null = did_by_year(cal, old, {2018: s(), 2021: s()}, fpr=0.01, n_boot=300)["fpr"]
    assert null["by_year"][2021][1] < 0 < null["by_year"][2021][2]
    one = did_by_year(cal, old, {2021: s()}, n_boot=50)           # a single year must not crash the slope
    assert "slope" in one["fpr"]
