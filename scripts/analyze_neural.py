"""Analysis of the neural runs per READING_RULES_NEURAL.md. Usage: python scripts/analyze_neural.py --mask on [--runs runs]
Reads runs/{E,L}{rep}_{mask}/scores.parquet; writes data/results/neural_results_mask{on,off}.json."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from era_cutoff.analysis import did_by_year

ap = argparse.ArgumentParser(); ap.add_argument("--mask", choices=["on", "off"], required=True)
ap.add_argument("--runs", default="runs"); ap.add_argument("--n-boot", type=int, default=2000); args = ap.parse_args()
YEARS = (2018, 2019, 2020, 2021)
S = {}
for arm in "EL":
    for r in (1, 2, 3):
        d = pd.read_parquet(Path(args.runs) / f"{arm}{r}_{args.mask}" / "scores.parquet")
        S[f"{arm}{r}"] = {k: g.sort_values("id") for k, g in d.groupby("set")}


def pair(x, y, fpr):
    for k in S[x]:
        assert (S[x][k].id.to_numpy() == S[y][k].id.to_numpy()).all(), f"unpaired ids in {k}"
    s = lambda k: {"A": S[x][k].score.to_numpy(), "B": S[y][k].score.to_numpy()}
    return did_by_year(s("calib"), s("old_test"), {v: s(str(v)) for v in YEARS}, fpr=fpr, n_boot=args.n_boot, seed=0)


res = {"mask": args.mask, "E_vs_L": {}, "negative_control_E_vs_E": {}, "exploratory_fpr0.001": {}}
for r in (1, 2, 3):
    res["E_vs_L"][r] = pair(f"E{r}", f"L{r}", 0.01)
    res["exploratory_fpr0.001"][r] = pair(f"E{r}", f"L{r}", 0.001)
for i, j in ((1, 2), (1, 3), (2, 3)):
    res["negative_control_E_vs_E"][f"E{i}_vs_E{j}"] = pair(f"E{i}", f"E{j}", 0.01)
f21 = {r: res["E_vs_L"][r]["fpr"]["by_year"][2021] for r in (1, 2, 3)}
slope = {r: res["E_vs_L"][r]["fpr"]["slope"] for r in (1, 2, 3)}
neg_ok = all(v["fpr"]["by_year"][2021][1] <= 0 <= v["fpr"]["by_year"][2021][2] for v in res["negative_control_E_vs_E"].values())
cut = all(v[1] > 0 for v in f21.values())
within = all(v[1] >= -0.005 and v[2] <= 0.005 for v in f21.values()) and all(v[1] >= -0.0015 and v[2] <= 0.0015 for v in slope.values())
res["verdict"] = {"fpr_effect_2021": f21, "fpr_slope_per_year": slope, "negative_controls_cover_zero": neg_ok,
                  "cutoff_effect": cut, "dose_response": all(v[1] > 0 for v in slope.values()),
                  "verdict": "cutoff effect" if cut else ("no practically important effect" if within and neg_ok else "inconclusive")}
Path("data/results").mkdir(exist_ok=True, parents=True)
json.dump(res, open(f"data/results/neural_results_mask{args.mask}.json", "w"), indent=1, default=float)
for r in (1, 2, 3):
    f = res["E_vs_L"][r]["fpr"]; l = res["E_vs_L"][r]["logodds"]
    print(f"rep {r} FPR: " + " ".join(f"{y}: {e[0]*100:+.2f} [{e[1]*100:+.2f},{e[2]*100:+.2f}]" for y, e in f["by_year"].items()) + f" | slope {f['slope'][0]*100:+.3f} pp/yr")
    print(f"      logodds: " + " ".join(f"{y}: {e[0]:+.3f}" for y, e in l["by_year"].items()) + f" | slope {l['slope'][0]:+.4f} [{l['slope'][1]:+.4f},{l['slope'][2]:+.4f}]")
print("verdict:", res["verdict"]["verdict"], "| dose-response:", res["verdict"]["dose_response"], "| neg controls ok:", neg_ok)
