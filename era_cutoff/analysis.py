"""Threshold calibration and the difference-in-differences effect with a paired bootstrap.

Scores are log-odds (higher = more AI-like). Thresholds come straight from the human calibration scores,
with NO floor (upstream calibrate_thresholds never returns below 0.5, which silently breaks matched FPRs).

effect = [A(new) - A(old)] - [B(new) - B(old)], for
  * fpr:     false-positive rate at the model's own threshold set on its calibration scores
  * logodds: mean log-odds, divided by that model's SD on the calibration set
Bootstrap resamples papers; each paper's A and B scores stay paired.
"""
from __future__ import annotations

import numpy as np


def calibrate_threshold(human_scores, fpr: float) -> float:
    """Smallest-possible threshold t with mean(score > t) <= fpr on the calibration scores."""
    s = np.asarray(human_scores, dtype=float)
    k = int(np.floor(fpr * len(s)))  # exceedances allowed
    return float(np.partition(s, len(s) - 1 - k)[len(s) - 1 - k])


def fpr_at(scores, thr: float) -> float:
    return float(np.mean(np.asarray(scores) > thr))


def _cells(cal, old, new, fpr, rows):
    """Per-model (old, new) statistics for one set of resampled rows. cal/old/new: dict model -> score array."""
    out = {}
    for m in ("A", "B"):
        c, o, n = cal[m][rows["cal"]], old[m][rows["old"]], new[m][rows["new"]]
        thr = calibrate_threshold(c, fpr)
        sd = c.std()
        out[m] = {"fpr_old": fpr_at(o, thr), "fpr_new": fpr_at(n, thr),
                  "lo_old": o.mean() / sd, "lo_new": n.mean() / sd}
    return out


def _effects(cells):
    a, b = cells["A"], cells["B"]
    return {"fpr": (a["fpr_new"] - a["fpr_old"]) - (b["fpr_new"] - b["fpr_old"]),
            "logodds": (a["lo_new"] - a["lo_old"]) - (b["lo_new"] - b["lo_old"])}


def did_effect(cal, old, new, fpr: float = 0.01, n_boot: int = 2000, seed: int = 0, resample_calibration: bool = True):
    """cal/old/new: dict {"A": scores, "B": scores}; A and B arrays in a set are paired (same papers, same order).

    Returns {"cells": point estimates, "effect": {metric: (estimate, lo95, hi95)}}.
    If resample_calibration, threshold noise is included in the intervals.
    """
    cal, old, new = ({m: np.asarray(d[m], float) for m in "AB"} for d in (cal, old, new))
    for d in (cal, old, new):
        assert len(d["A"]) == len(d["B"]), "A and B scores must be paired"
    n_cal, n_old, n_new = len(cal["A"]), len(old["A"]), len(new["A"])
    full = {"cal": np.arange(n_cal), "old": np.arange(n_old), "new": np.arange(n_new)}
    point_cells = _cells(cal, old, new, fpr, full)
    point = _effects(point_cells)

    rng = np.random.default_rng(seed)
    draws = {"fpr": np.empty(n_boot), "logodds": np.empty(n_boot)}
    for b in range(n_boot):
        rows = {"cal": rng.integers(0, n_cal, n_cal) if resample_calibration else full["cal"],
                "old": rng.integers(0, n_old, n_old), "new": rng.integers(0, n_new, n_new)}
        e = _effects(_cells(cal, old, new, fpr, rows))
        for k in draws:
            draws[k][b] = e[k]
    ci = {k: (point[k], *np.percentile(draws[k], [2.5, 97.5])) for k in draws}
    return {"cells": point_cells, "effect": ci, "fpr_target": fpr}
