"""Date-based split builder with field x length matching.

Every set (test, calibration, train, dev) is drawn per year with the SAME reference mix over
(field, length-bin) cells, so field and length cannot masquerade as language drift. Draws are
consecutive slices of one seeded shuffle per (year, cell), so all sets are disjoint by construction
and replicates are independent random samples without replacement.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

KEEP_FIELDS = ("physics", "math", "cs")  # everything else -> "other"


class InfeasibleError(RuntimeError):
    pass


@dataclass
class Config:
    seed: int = 20260101
    n_calib: int = 10_500          # 2016-2017
    n_old_test: int = 10_500       # 2016-2017
    n_new_test: int = 10_500       # 2021
    n_recall_docs: int = 1_000     # subset of each test set that also gets an AI mirror, for recall
    n_train_per_year: int = 1_000  # 8 yrs -> 8,000 per model
    n_dev_per_year: int = 100
    replicates: int = 3
    a_years: tuple = tuple(range(2010, 2018))
    b_years: tuple = tuple(range(2014, 2022))
    old_years: tuple = (2016, 2017)
    new_years: tuple = (2021,)
    pos_years: tuple = tuple(range(2000, 2006))
    pos_n: int = 8_000
    pos_dev_per_year: int = 100
    ref_years: tuple = tuple(range(2010, 2022))
    edges: tuple = ()              # length-bin edges; derived from data if empty


def derive_edges(pool: pd.DataFrame, years, qs=(0.25, 0.5, 0.75)) -> tuple:
    q = pool.loc[pool["year"].isin(years), "n_words"].quantile(list(qs))
    return tuple(int(round(v)) for v in q)


def add_cells(pool: pd.DataFrame, edges) -> pd.DataFrame:
    p = pool.copy()
    p["field_g"] = p["field"].where(p["field"].isin(KEEP_FIELDS), "other")
    p["len_bin"] = np.searchsorted(np.asarray(edges), p["n_words"].to_numpy(), side="right")
    p["cell"] = p["field_g"] + "|L" + p["len_bin"].astype(str)
    return p


def reference_shares(p: pd.DataFrame, years) -> pd.Series:
    """Joint (field, length-bin) share, each reference year weighted equally."""
    sub = p[p["year"].isin(years)]
    per_year = sub.groupby(["year", "cell"]).size().unstack(fill_value=0)
    per_year = per_year.div(per_year.sum(axis=1), axis=0)
    ref = per_year.mean(axis=0)
    return (ref / ref.sum()).sort_index()


def allocate(n: int, shares: pd.Series) -> pd.Series:
    """Largest-remainder integer allocation of n over shares (deterministic tie-break by index order)."""
    raw = shares / shares.sum() * n
    base = np.floor(raw).astype(int)
    rem = n - int(base.sum())
    order = (raw - base).sort_values(ascending=False, kind="stable").index[:rem]
    base.loc[order] += 1
    return base


def split_even(n: int, years) -> dict:
    years = list(years)
    q = allocate(n, pd.Series(1.0, index=years))
    return {int(y): int(q[y]) for y in years}


def split_capped(n: int, caps: dict) -> dict:
    """Even split of n over years, but no year above its cap; the shortfall is spread over the other years."""
    alloc = {int(y): 0 for y in caps}
    open_, remaining = list(alloc), n
    while remaining > 0:
        if not open_:
            raise InfeasibleError(f"cannot place {remaining} more documents: every year is at capacity")
        share = split_even(remaining, open_)
        over = [y for y in open_ if alloc[y] + share[y] > caps[y]]
        if not over:
            for y in open_:
                alloc[y] += share[y]
            remaining = 0
        else:
            for y in over:
                remaining -= caps[y] - alloc[y]
                alloc[y] = caps[y]
                open_.remove(y)
    return alloc


class Sampler:
    """Without-replacement, cell-matched draws from a pool."""

    def __init__(self, p: pd.DataFrame, ref: pd.Series, seed: int):
        rng = np.random.default_rng(seed)
        self.ref = ref
        self.p = p.set_index("id")
        self.avail: dict = {}
        self.ptr: dict = {}
        for (y, c), g in p.groupby(["year", "cell"], sort=True):
            ids = g["id"].to_numpy().copy()
            rng.shuffle(ids)
            self.avail[(int(y), c)] = ids
            self.ptr[(int(y), c)] = 0

    def _have(self, year: int, c: str) -> int:
        return len(self.avail.get((int(year), c), ())) - self.ptr.get((int(year), c), 0)

    def can_take(self, year: int, ns) -> bool:
        """Dry run: could take(year, n) succeed for each n in ns, in order (earlier takes use up cells)?"""
        left: dict = {}
        for n in ns:
            for c, k in allocate(n, self.ref).items():
                if k and left.setdefault(c, self._have(year, c)) < k:
                    return False
                if k:
                    left[c] -= k
        return True

    def capacity(self, year: int, then: int = 0) -> int:
        """Largest m such that take(year, m) followed by take(year, then) both succeed."""
        lo, hi = 0, sum(max(0, self._have(year, c)) for c in self.ref.index)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if self.can_take(year, [mid, then]) else (lo, mid - 1)
        while lo > 0 and not self.can_take(year, [lo, then]):   # largest-remainder rounding is not strictly monotone
            lo -= 1
        return lo if self.can_take(year, [lo, then]) else 0

    def take(self, year: int, n: int) -> list:
        if n == 0:
            return []
        quota = allocate(n, self.ref)
        out = []
        for c, k in quota.items():
            if k == 0:
                continue
            key = (int(year), c)
            have = len(self.avail.get(key, ())) - self.ptr.get(key, 0)
            if have < k:
                raise InfeasibleError(f"year {year} cell {c}: need {k}, only {have} left")
            s = self.ptr[key]
            out.extend(self.avail[key][s:s + k].tolist())
            self.ptr[key] = s + k
        return out


def subsample_matched(ids, p_by_id: pd.DataFrame, n: int, ref: pd.Series, rng) -> list:
    """Pick n of `ids` matching the reference cell mix (used for the recall-mirror subsets)."""
    cells = p_by_id.loc[ids, "cell"]
    quota = allocate(n, ref)
    out = []
    for c, k in quota.items():
        pool_c = cells.index[cells.to_numpy() == c].to_numpy()
        if len(pool_c) < k:
            raise InfeasibleError(f"recall subset cell {c}: need {k}, have {len(pool_c)}")
        out.extend(rng.choice(pool_c, size=k, replace=False).tolist())
    return out


def build_splits(pool: pd.DataFrame, cfg: Config):
    """Return (assignments, manifest). `pool` must already be the eligible-paper index."""
    edges = cfg.edges or derive_edges(pool, cfg.ref_years)
    p = add_cells(pool, edges)
    ref = reference_shares(p, cfg.ref_years)
    smp = Sampler(p, ref, cfg.seed)
    rng = np.random.default_rng(cfg.seed + 1)
    rows: list = []

    def add(role, rep, ids, recall=False):
        rows.extend((role, rep, i, recall) for i in ids)

    def draw(years_n: dict):
        return [i for y, n in years_n.items() for i in smp.take(y, n)]

    # 1) held-out human sets (never used in training), tests first so they cannot be starved
    add("calib", 0, draw(split_even(cfg.n_calib, cfg.old_years)))
    old = draw(split_even(cfg.n_old_test, cfg.old_years))
    new = draw(split_even(cfg.n_new_test, cfg.new_years))
    pb = p.set_index("id")
    old_recall = set(subsample_matched(old, pb, cfg.n_recall_docs, ref, rng))
    new_recall = set(subsample_matched(new, pb, cfg.n_recall_docs, ref, rng))
    rows.extend(("old_test", 0, i, i in old_recall) for i in old)
    rows.extend(("new_test", 0, i, i in new_recall) for i in new)

    # 2) per replicate: A (early cutoff) and B (control); overlap years share the same documents
    shared_years = sorted(set(cfg.a_years) & set(cfg.b_years))
    a_only = [y for y in cfg.a_years if y not in shared_years]
    b_only = [y for y in cfg.b_years if y not in shared_years]
    for r in range(1, cfg.replicates + 1):
        for kind, per_year in (("train", cfg.n_train_per_year), ("dev", cfg.n_dev_per_year)):
            sh = draw({y: per_year for y in shared_years})
            ao = draw({y: per_year for y in a_only})
            bo = draw({y: per_year for y in b_only})
            add(f"{kind}_A", r, ao + sh)
            add(f"{kind}_B", r, sh + bo)

    # 3) positive control: human text from the far past (replicate 1 only)
    # Early years are scarce in some cells (e.g. cs in 2000), so match the mix exactly and, if needed,
    # give up even sampling by year for this control only; the allocation is recorded in the manifest.
    caps = {y: smp.capacity(y, then=cfg.pos_dev_per_year) for y in cfg.pos_years}
    pos_alloc = split_capped(cfg.pos_n, caps)
    add("train_pos", 1, draw(pos_alloc))
    dev_alloc = {y: (cfg.pos_dev_per_year if smp.can_take(y, [cfg.pos_dev_per_year]) else 0) for y in cfg.pos_years}
    add("dev_pos", 1, draw(dev_alloc))

    a = pd.DataFrame(rows, columns=["role", "replicate", "id", "recall"])
    a = a.merge(p[["id", "year", "field_g", "len_bin", "cell", "n_words", "text_hash"]], on="id", how="left")
    manifest = {
        "config": asdict(cfg), "length_bin_edges": list(edges),
        "reference_shares": {k: float(v) for k, v in ref.items()},
        "eligible_pool_size": int(len(pool)),
        "positive_control_docs_per_year": {int(k): int(v) for k, v in pos_alloc.items()},
        "positive_control_dev_per_year": {int(k): int(v) for k, v in dev_alloc.items()},
        "positive_control_even_by_year": pos_alloc == split_even(cfg.pos_n, cfg.pos_years),
        "set_sizes": {f"{r}/{k}": int(v) for (r, k), v in a.groupby(["role", "replicate"]).size().items()},
    }
    return a, manifest, ref


TESTS_AND_CALIB = ("calib", "old_test", "new_test")


def validate(a: pd.DataFrame, pool: pd.DataFrame, cfg: Config, ref: pd.Series, tol: float = 0.01) -> None:
    """Raise AssertionError listing every violated invariant."""
    errs: list[str] = []
    elig_ids = set(pool["id"])
    if not set(a["id"]) <= elig_ids:
        errs.append("some assigned ids are not in the eligible pool (revised after cutoff / ineligible)")
    if a.duplicated(["role", "replicate", "id"]).any():
        errs.append("duplicate id within a set")

    # year ranges per role
    allowed = {"calib": cfg.old_years, "old_test": cfg.old_years, "new_test": cfg.new_years,
               "train_A": cfg.a_years, "dev_A": cfg.a_years, "train_B": cfg.b_years, "dev_B": cfg.b_years,
               "train_pos": cfg.pos_years, "dev_pos": cfg.pos_years}
    for role, yrs in allowed.items():
        got = set(a.loc[a.role == role, "year"])
        if not got <= set(yrs):
            errs.append(f"{role}: years outside {sorted(yrs)}: {sorted(got - set(yrs))}")

    # disjointness. A and B may share only documents in their overlapping years, within one replicate
    held = a[a.role.isin(TESTS_AND_CALIB)]
    if held.duplicated("id").any():
        errs.append("calibration/old/new test sets overlap each other")
    trainish = a[~a.role.isin(TESTS_AND_CALIB)]
    if set(held.id) & set(trainish.id):
        errs.append("a held-out set shares documents with a training/dev set")
    shared_years = set(cfg.a_years) & set(cfg.b_years)
    tr = trainish.copy()
    tr["grp"] = tr.role.str.split("_").str[1]
    for r, g in tr.groupby("replicate"):
        for kind in ("train", "dev"):
            ga = set(g.loc[g.role == f"{kind}_A", "id"])
            gb = set(g.loc[g.role == f"{kind}_B", "id"])
            both = ga & gb
            yrs = set(g.loc[g.id.isin(both), "year"])
            if not yrs <= shared_years:
                errs.append(f"rep {r} {kind}: A and B share documents outside overlapping years")
        if set(g.loc[g.role.str.startswith("train"), "id"]) & set(g.loc[g.role.str.startswith("dev"), "id"]):
            errs.append(f"rep {r}: train and dev overlap")
    # across replicates (and the positive control) nothing may be reused
    u = tr.drop_duplicates(["replicate", "id"])
    if u.duplicated("id").any():
        errs.append("a document is reused across replicates / positive control")
    # normalised-text duplicates across everything
    if a.drop_duplicates("id").duplicated("text_hash").any():
        errs.append("normalised-text duplicates across sets")

    # matched distributions: every set vs the reference cell mix
    for (role, rep), g in a.groupby(["role", "replicate"]):
        share = g.groupby("cell").size().reindex(ref.index, fill_value=0) / len(g)
        worst = float((share - ref).abs().max())
        # integer rounding alone can move a cell by 1/(per-year n) = n_years/N, so scale the tolerance
        limit = max(tol, 1.01 * g["year"].nunique() / len(g))
        if worst > limit:
            errs.append(f"{role}/{rep}: max |cell share - reference| = {worst:.4f} > {limit:.4f}")
    if errs:
        raise AssertionError("split validation failed:\n  - " + "\n  - ".join(errs))
