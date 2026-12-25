import numpy as np
import pandas as pd
import pytest

from era_cutoff.pool import eligible, CUTOFF
from era_cutoff.splits import (Config, InfeasibleError, add_cells, allocate, build_splits, split_capped, split_even, validate)


def synth_pool(per_year=4000, seed=0):
    """Synthetic eligible pool with strong field and length drift by year."""
    rng = np.random.default_rng(seed)
    rows = []
    for y in range(2000, 2022):
        t = (y - 2000) / 21
        pf = np.array([0.85 - 0.5 * t, 0.10 + 0.1 * t, 0.03 + 0.37 * t, 0.02 + 0.03 * t])  # physics, math, cs, stat
        pf /= pf.sum()
        f = rng.choice(["physics", "math", "cs", "stat"], size=per_year, p=pf)
        n = np.clip(rng.normal(105 + 55 * t, 40, per_year), 50, 600).astype(int)
        rows.append(pd.DataFrame({"id": [f"{y}.{i:05d}" for i in range(per_year)], "year": y, "field": f, "n_words": n,
                                  "text_hash": [f"h{y}_{i}" for i in range(per_year)]}))
    return pd.concat(rows, ignore_index=True)


SMALL = dict(n_calib=400, n_old_test=400, n_new_test=400, n_recall_docs=50, n_train_per_year=40, n_dev_per_year=10,
             replicates=3, pos_n=120, pos_dev_per_year=10)


@pytest.fixture(scope="module")
def built():
    pool = synth_pool()
    cfg = Config(**SMALL)
    a, man, ref = build_splits(pool, cfg)
    return pool, cfg, a, man, ref


def test_valid_build_passes_and_sizes(built):
    pool, cfg, a, man, ref = built
    validate(a, pool, cfg, ref)
    sz = a.groupby(["role", "replicate"]).size()
    assert sz[("calib", 0)] == 400 and sz[("old_test", 0)] == 400 and sz[("new_test", 0)] == 400
    for r in (1, 2, 3):
        assert sz[("train_A", r)] == 8 * 40 and sz[("train_B", r)] == 8 * 40
        assert sz[("dev_A", r)] == 80 and sz[("dev_B", r)] == 80
    assert sz[("train_pos", 1)] == 120
    assert a[(a.role == "old_test")].recall.sum() == 50 and a[(a.role == "new_test")].recall.sum() == 50


def test_year_ranges(built):
    _, cfg, a, _, _ = built
    y = lambda role: set(a.loc[a.role == role, "year"])
    assert y("calib") == {2016, 2017} and y("old_test") == {2016, 2017} and y("new_test") == {2021}
    assert y("train_A") == set(range(2010, 2018)) and y("train_B") == set(range(2014, 2022))
    assert y("train_pos") == set(range(2000, 2006))


def test_no_overlap_between_held_out_and_training(built):
    _, _, a, _, _ = built
    held = set(a[a.role.isin(["calib", "old_test", "new_test"])].id)
    assert len(held) == 1200
    assert not held & set(a[~a.role.isin(["calib", "old_test", "new_test"])].id)


def test_ab_share_only_overlap_years_and_replicates_disjoint(built):
    _, _, a, _, _ = built
    for r in (1, 2, 3):
        ga = set(a[(a.role == "train_A") & (a.replicate == r)].id)
        gb = set(a[(a.role == "train_B") & (a.replicate == r)].id)
        shared = ga & gb
        assert len(shared) == 4 * 40
        assert set(a[a.id.isin(shared)].year) == {2014, 2015, 2016, 2017}
    ids = [set(a[(a.role.isin(["train_A", "train_B", "dev_A", "dev_B"])) & (a.replicate == r)].id) for r in (1, 2, 3)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_matched_distributions_despite_drift(built):
    pool, cfg, a, man, ref = built
    p = add_cells(pool, man["length_bin_edges"])
    raw = p[p.year.isin([2010, 2021])].groupby("year").apply(lambda g: (g.field_g == "cs").mean(), include_groups=False)
    assert raw[2021] - raw[2010] > 0.15  # the raw pool really drifts
    old, new = a[a.role == "old_test"], a[a.role == "new_test"]
    for f in ("physics", "math", "cs", "other"):
        assert abs((old.field_g == f).mean() - (new.field_g == f).mean()) < 0.02
    assert abs(old.n_words.mean() - new.n_words.mean()) < 6  # raw 2017 vs 2021 means differ by ~15+ words in this pool
    ta, tb = a[a.role == "train_A"], a[a.role == "train_B"]
    assert abs((ta.field_g == "cs").mean() - (tb.field_g == "cs").mean()) < 0.02


def test_deterministic_and_seed_sensitive():
    pool = synth_pool()
    a1, _, _ = build_splits(pool, Config(**SMALL))
    a2, _, _ = build_splits(pool, Config(**SMALL))
    a3, _, _ = build_splits(pool, Config(seed=7, **SMALL))
    assert a1.equals(a2)
    assert not a1.id.equals(a3.id)


def test_validate_catches_violations(built):
    pool, cfg, a, _, ref = built
    # held-out doc leaked into training
    bad = a.copy()
    leak = bad[bad.role == "old_test"].iloc[0].copy(); leak["role"], leak["replicate"] = "train_A", 1
    with pytest.raises(AssertionError, match="held-out"):
        validate(pd.concat([bad, leak.to_frame().T], ignore_index=True).astype(a.dtypes.to_dict()), pool, cfg, ref)
    # wrong year range (a 2021 doc in model A)
    bad = a.copy(); i = bad.index[bad.role == "train_A"][0]; bad.loc[i, "year"] = 2021
    with pytest.raises(AssertionError, match="years outside"):
        validate(bad, pool, cfg, ref)
    # doc reused across replicates
    bad = a.copy(); rep2 = bad[(bad.role == "train_A") & (bad.replicate == 2)].index[0]
    bad.loc[rep2, "id"] = bad[(bad.role == "train_A") & (bad.replicate == 1)].id.iloc[0]
    with pytest.raises(AssertionError, match="reused"):
        validate(bad, pool, cfg, ref)
    # doc revised after cutoff = not in eligible pool
    with pytest.raises(AssertionError, match="not in the eligible pool"):
        validate(a, pool[pool.id != a.id.iloc[0]], cfg, ref)
    # mismatched distribution: all cs in the new test
    bad = a.copy(); idx = bad.index[bad.role == "new_test"]; bad.loc[idx, "cell"] = bad.loc[idx[0], "cell"]
    with pytest.raises(AssertionError, match="cell share"):
        validate(bad, pool, cfg, ref)


def test_infeasible_raises_not_silently_relaxes():
    pool = synth_pool(per_year=300)
    with pytest.raises(InfeasibleError):
        build_splits(pool, Config(**SMALL))


def test_allocate_exact_and_even():
    s = pd.Series([0.333, 0.333, 0.334])
    assert allocate(100, s).sum() == 100 and allocate(7, s).sum() == 7
    assert sum(split_even(8000, range(2000, 2006)).values()) == 8000


def test_eligible_filters():
    ts = lambda s: pd.Timestamp(s, tz="UTC")
    pool = pd.DataFrame({
        "id": ["a", "b", "c", "d", "e", "f"], "year": 2021, "field": "cs",
        "n_words": [100, 100, 100, 100, 30, 100],
        "text_hash": ["h1", "h2", "h3", "h3", "h5", "h6"],
        "last_version": [ts("2021-05-01"), ts("2022-11-02"), ts("2022-10-31"), ts("2021-01-01"), ts("2021-01-01"), pd.NaT],
        "withdrawn": [False, False, False, False, False, False],
        "en_frac": [0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
    })
    assert list(eligible(pool).id) == ["a", "c"]   # b revised after cutoff, d dup text of c, e short, f unparseable
    pool.loc[0, "withdrawn"] = True
    assert list(eligible(pool).id) == ["c"]
    pool.loc[2, "en_frac"] = 0.04                   # French abstract is dropped; its same-text twin d is then no longer a duplicate
    assert list(eligible(pool).id) == ["d"]


def test_split_capped():
    assert split_capped(100, {1: 50, 2: 50, 3: 50}) == {1: 34, 2: 33, 3: 33}
    out = split_capped(100, {1: 10, 2: 100, 3: 100})
    assert out[1] == 10 and sum(out.values()) == 100 and out[2] + out[3] == 90
    with pytest.raises(InfeasibleError):
        split_capped(100, {1: 10, 2: 20})


def test_positive_control_falls_back_to_uneven_years_but_stays_matched():
    pool = synth_pool()
    scarce = (pool.year == 2000) & (pool.index % 20 != 0)       # keep only 5% of 2000
    pool = pool[~scarce].reset_index(drop=True)
    cfg = Config(**{**SMALL, "pos_n": 900})
    a, man, ref = build_splits(pool, cfg)
    validate(a, pool, cfg, ref)
    alloc = man["positive_control_docs_per_year"]
    assert sum(alloc.values()) == 900 and alloc[2000] < alloc[2005] and alloc[2002] < alloc[2005]
    assert man["positive_control_even_by_year"] is False
