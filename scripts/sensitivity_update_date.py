"""Sensitivity to the code-review finding that eligible() ignored update_date (metadata updated on/after 2022-11-01).
Re-scores nothing: drops those papers from the TEST sets and recomputes the effects from the saved scores.
Training sets cannot be cleaned without retraining; their flagged share is reported. Output: data/results/sensitivity_update_date.json"""
import json, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from era_cutoff.analysis import did_effect, did_by_year
from era_cutoff.pool import CUTOFF, eligible

pool = eligible(pd.read_parquet("data/pool_all.parquet"))
flag = dict(zip(pool.id, pool.update_date >= CUTOFF))
res = {"flagged_share": {}, "pilot": {}, "rep13": {}, "neural": {}}
ids = lambda a, role, rep=0: a[(a.role == role) & (a.replicate == rep)].sort_values("id").id.to_numpy()
for name, path in (("pilot", "data/splits/assignments.parquet"), ("rep13", "data/splits_rep13/assignments.parquet")):
    a = pd.read_parquet(path)
    res["flagged_share"][name] = {f"{r}": float(np.mean([flag[i] for i in a[a.role == r].id])) for r in a.role.unique()}
y20 = pd.read_parquet("data/splits_years20k/assignments.parquet")
res["flagged_share"]["years20k"] = {str(k): float(np.mean([flag[i] for i in g.id])) for k, g in y20.groupby("year")}


def keep(idarr): return np.array([not flag[i] for i in idarr])


for name, path, scores, new in (("pilot", "data/splits/assignments.parquet", "data/results/scores_mask{}.parquet", "new_test"),
                                ("rep13", "data/splits_rep13/assignments.parquet", "data/results/rep13_scores_mask{}.parquet", "new_test")):
    a = pd.read_parquet(path)
    order = {k: ids(a, k) for k in ("calib", "old_test", "new_test")}
    for mask in ("on", "off"):
        S = pd.read_parquet(scores.format(mask)); out = {}
        sel = lambda m, k, f: S[(S.model == m) & (S.set == k)].sort_values("pos").score.to_numpy()[f]
        fl = {k: keep(order[k]) for k in order}
        for r in (1, 2, 3):
            def run(filt):
                g = lambda k: {"A": sel(f"A{r}", k, fl[k] if filt else slice(None)), "B": sel(f"B{r}", k, fl[k] if filt else slice(None))}
                return did_effect(g("calib"), g("old_test"), g(new), fpr=0.01, n_boot=1000, seed=0)["effect"]["fpr"]
            out[r] = {"all": run(False), "unflagged_tests_only": run(True)}
        res[name][mask] = out
for mask in ("on", "off"):
    S = {f"{a}{r}": pd.read_parquet(f"runs/{a}{r}_{mask}/scores.parquet") for a in "EL" for r in (1, 2, 3)}; out = {}
    for r in (1, 2, 3):
        def run(filt):
            def g(k):
                d = {a: S[f"{a}{r}"][S[f"{a}{r}"].set == k].sort_values("id") for a in "EL"}
                f = keep(d["E"].id.to_numpy()) if filt else slice(None)
                return {"A": d["E"].score.to_numpy()[f], "B": d["L"].score.to_numpy()[f]}
            return did_by_year(g("calib"), g("old_test"), {v: g(str(v)) for v in (2018, 2019, 2020, 2021)}, n_boot=1000)["fpr"]["by_year"][2021]
        out[r] = {"all": run(False), "unflagged_tests_only": run(True)}
    res["neural"][mask] = out
json.dump(res, open("data/results/sensitivity_update_date.json", "w"), indent=1, default=float)
print("flagged share (update_date >= 2022-11-01):"); print(json.dumps(res["flagged_share"], indent=0, default=lambda x: round(x, 4))[:1500])
for sec in ("pilot", "rep13", "neural"):
    for mask in ("on", "off"):
        print(sec, mask, "2021/new FPR effect pp, all -> unflagged tests:")
        for r, v in res[sec][mask].items():
            f = lambda t: f"{t[0]*100:+.2f} [{t[1]*100:+.2f},{t[2]*100:+.2f}]"
            print(f"   rep {r}: {f(v['all'])} -> {f(v['unflagged_tests_only'])}")
