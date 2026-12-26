"""Scenario extrapolation per SCENARIO_METHOD.md (exploratory, illustrative). Usage: python scripts/scenario.py [runs_dir]   (default runs; the archived scores are in archive/neural_runs)
rho = [FPR_E(2021)/FPR_E(old)] / [FPR_L(2021)/FPR_L(old)] at the 1% calibration threshold; scenario FPR = 0.0041% * rho**(g/4)."""
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from era_cutoff.analysis import calibrate_threshold

BASE = 0.0041e-2           # Pangram 4 model card: 41 / 1,000,000 English FineWeb human docs
GAPS = (1, 2, 4, 8); NB = 2000
RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs"
Path("data/results").mkdir(parents=True, exist_ok=True)
out = {"rho": {}, "scenario": {}}
rng = np.random.default_rng(0)
for mask in ("on", "off"):
    for r in (1, 2, 3):
        S = {a: pd.read_parquet(f"{RUNS}/{a}{r}_{mask}/scores.parquet") for a in "EL"}
        g = lambda a, k: S[a][S[a].set == k].sort_values("id").score.to_numpy()
        cal, old, new = ({a: g(a, k) for a in "EL"} for k in ("calib", "old_test", "2021"))

        def rho(rows):
            f = {}
            for a in "EL":
                t = calibrate_threshold(cal[a][rows[0]], 0.01)
                f[a] = (np.mean(old[a][rows[1]] > t), np.mean(new[a][rows[2]] > t))
            return (f["E"][1] / f["E"][0]) / (f["L"][1] / f["L"][0]), f
        full = [np.arange(len(x["E"])) for x in (cal, old, new)]
        pt, f = rho(full)
        bs = np.array([rho([rng.integers(0, n, n) for n in map(len, (cal["E"], old["E"], new["E"]))])[0] for _ in range(NB)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out["rho"][f"{mask}_rep{r}"] = {"rho": pt, "lo": float(lo), "hi": float(hi), "E_old": f["E"][0], "E_2021": f["E"][1], "L_old": f["L"][0], "L_2021": f["L"][1]}
        out["scenario"][f"{mask}_rep{r}"] = {str(gap): [BASE * x ** (gap / 4) for x in (pt, lo, hi)] for gap in GAPS}
json.dump(out, open("data/results/scenario.json", "w"), indent=1, default=float)
print("rho at 2021 (4 years after cutoff), 1% threshold:")
for k, v in out["rho"].items():
    print(f"  {k}: rho {v['rho']:.2f} [{v['lo']:.2f},{v['hi']:.2f}]  E {v['E_old']*100:.2f}->{v['E_2021']*100:.2f}%  L {v['L_old']*100:.2f}->{v['L_2021']*100:.2f}%")
print("\nscenario FPR (% of human docs) = 0.0041% * rho^(gap/4); point (95% lo-hi) by gap in years:")
for k, v in out["scenario"].items():
    print("  " + k + ": " + "  ".join(f"g={g}: {x[0]*100:.4f} ({x[1]*100:.4f}-{x[2]*100:.4f})" for g, x in v.items()))
