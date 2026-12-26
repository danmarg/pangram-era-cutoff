"""Year-by-year dose-response preview. Follows READING_RULES_YEARS.md. Usage: python scripts/run_years.py --mask on|off
Outputs data/results/years_scores_mask*.parquet and years_results_mask*.json"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from era_cutoff.analysis import did_by_year
from era_cutoff.detector import fit
from era_cutoff.texts import fetch_texts

ap = argparse.ArgumentParser(); ap.add_argument("--mask", choices=["on", "off"], required=True)
ap.add_argument("--n-boot", type=int, default=2000); args = ap.parse_args()
OUT = Path("data/results")
a = pd.read_parquet("data/splits/assignments.parquet"); y = pd.read_parquet("data/splits_years/assignments.parquet")
mirrors = {}
for l in open("data/mirrors/fresh.jsonl"):
    r = json.loads(l); mirrors[r["source_id"]] = r["text"]
both = pd.concat([a[["id", "year"]], y[["id", "year"]]]).drop_duplicates("id")
texts = fetch_texts("data/raw", both.set_index("id")["year"])
ids = lambda role, rep: a[(a.role == role) & (a.replicate == rep)].sort_values("id").id.tolist()
def pairs(role, rep):
    k = [i for i in ids(role, rep) if i in mirrors]
    return [texts[i] for i in k], [mirrors[i] for i in k]
YEARS = (2018, 2019, 2020, 2021)
SETS = {"calib": ids("calib", 0), "old_test": ids("old_test", 0),
        **{str(v): y[y.year == v].sort_values("id").id.tolist() for v in YEARS}}
scores, log, t0 = {}, {}, time.time()
for r in (1, 2, 3):
    for m in "AB":
        th, ta = pairs(f"train_{m}", r); dh, da = pairs(f"dev_{m}", r)
        det = fit(th, ta, dh, da, mask_digits=args.mask == "on")
        scores[f"{m}{r}"] = {k: det.score([texts[i] for i in v]) for k, v in SETS.items()}
        log[f"{m}{r}"] = {"C": det.C, "pairs": len(th)}
        print(f"[mask={args.mask}] {m}{r}: C={det.C} pairs={len(th)} ({time.time()-t0:.0f}s)", flush=True); del det
pd.concat([pd.DataFrame({"model": n, "set": k, "pos": np.arange(len(v)), "score": v}) for n, d in scores.items() for k, v in d.items()]
          ).to_parquet(OUT / f"years_scores_mask{args.mask}.parquet")
res = {"mask": args.mask, "models": log, "by_replicate": {}}
for r in (1, 2, 3):
    s = lambda k: {"A": scores[f"A{r}"][k], "B": scores[f"B{r}"][k]}
    res["by_replicate"][r] = did_by_year(s("calib"), s("old_test"), {v: s(str(v)) for v in YEARS}, fpr=0.01, n_boot=args.n_boot, seed=0)
slope = {r: res["by_replicate"][r]["fpr"]["slope"] for r in (1, 2, 3)}
present = all(v[1] > 0 for v in slope.values()); flat = all(v[1] >= -0.0015 and v[2] <= 0.0015 for v in slope.values())
res["verdict"] = {"fpr_slope_per_year": slope, "dose_response_present": present, "no_important_trend": flat,
                  "verdict": "dose-response present" if present else ("no practically important trend" if flat else "inconclusive")}
json.dump(res, open(OUT / f"years_results_mask{args.mask}.json", "w"), indent=1, default=float)
for r in (1, 2, 3):
    f = res["by_replicate"][r]["fpr"]
    print(f"rep {r}: " + " ".join(f"{v}: {e[0]*100:+.2f} [{e[1]*100:+.2f},{e[2]*100:+.2f}]" for v, e in f["by_year"].items())
          + f" | slope {f['slope'][0]*100:+.3f} [{f['slope'][1]*100:+.3f},{f['slope'][2]*100:+.3f}] pp/yr")
print("verdict:", res["verdict"]["verdict"])
