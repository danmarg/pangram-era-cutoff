"""Pilot: train A, B (x3 replicates) and the positive control, score the held-out sets, compute effects.

Follows READING_RULES.md (committed before any test set was scored). One run per masking setting:
    python scripts/run_pilot.py --mask on     # primary
    python scripts/run_pilot.py --mask off    # secondary
Outputs: data/results/scores_mask{on,off}.parquet, results_mask{on,off}.json
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from era_cutoff.analysis import calibrate_threshold, did_effect, fpr_at
from era_cutoff.detector import fit, peak_rss_gb
from era_cutoff.texts import fetch_texts

ap = argparse.ArgumentParser()
ap.add_argument("--mask", choices=["on", "off"], required=True)
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--exclude-updated", action="store_true", help="sensitivity: drop papers whose arXiv update_date is on/after 2022-11-01 from ALL sets (output files get a _clean suffix)")
args = ap.parse_args()
MASK = args.mask == "on"
OUT = Path("data/results"); OUT.mkdir(parents=True, exist_ok=True)

a = pd.read_parquet("data/splits/assignments.parquet")
SUF = "_clean" if args.exclude_updated else ""
if args.exclude_updated:
    from era_cutoff.pool import CUTOFF
    _p = pd.read_parquet("data/pool_all.parquet", columns=["id", "update_date"])
    a = a[~a.id.isin(set(_p.id[_p.update_date >= CUTOFF]))]
mirrors = {}
for l in open("data/mirrors/fresh.jsonl"):
    r = json.loads(l); mirrors[r["source_id"]] = r["text"]          # one fresh mirror per document
need = a[~a.role.isin(["calib", "old_test", "new_test"]) | a.recall].drop_duplicates("id")
print(f"mirrors available for {need.id.isin(mirrors).sum()} of {len(need)} documents that need one")

texts = fetch_texts("data/raw", a.drop_duplicates("id").set_index("id")["year"])
print(f"loaded {len(texts)} abstracts, rss {peak_rss_gb():.2f} GB")


def ids(role, rep):
    return a[(a.role == role) & (a.replicate == rep)].sort_values("id").id.tolist()


def pairs(role, rep):
    """(human texts, AI texts) for documents that have a mirror."""
    keep = [i for i in ids(role, rep) if i in mirrors]
    return [texts[i] for i in keep], [mirrors[i] for i in keep], len(ids(role, rep)) - len(keep)


TEST = {k: ids(k, 0) for k in ("calib", "old_test", "new_test")}
RECALL = {k: a[(a.role == k) & a.recall].sort_values("id").id.tolist() for k in ("old_test", "new_test")}
missing_recall = {k: sum(i not in mirrors for i in v) for k, v in RECALL.items()}

models, scores, log = {}, {}, {}
t0 = time.time()
jobs = [(f"{m}{r}", f"train_{m}", f"dev_{m}", r) for r in (1, 2, 3) for m in "AB"] + [("P1", "train_pos", "dev_pos", 1)]
for name, tr_role, dv_role, rep in jobs:
    th, ta, miss_t = pairs(tr_role, rep)
    dh, da, miss_d = pairs(dv_role, rep)
    det = fit(th, ta, dh, da, mask_digits=MASK)                     # no feature caps: memory is not binding
    best = max(det.dev_table, key=lambda r: r["dev_auc"])
    log[name] = {"train_pairs": len(th), "dev_pairs": len(dh), "dropped_no_mirror": miss_t + miss_d,
                 "C": det.C, "dev_auc": best["dev_auc"], "dev_table": det.dev_table}
    scores[name] = {k: det.score([texts[i] for i in v]) for k, v in TEST.items()}
    scores[name]["recall_old"] = det.score([mirrors[i] for i in RECALL["old_test"] if i in mirrors])
    scores[name]["recall_new"] = det.score([mirrors[i] for i in RECALL["new_test"] if i in mirrors])
    print(f"[mask={args.mask}] {name}: pairs={len(th)} dropped={miss_t + miss_d} C={det.C} dev_auc={best['dev_auc']:.4f} "
          f"({time.time() - t0:.0f}s, rss {peak_rss_gb():.2f} GB)", flush=True)
    del det

# raw scores, so any later analysis can be rerun without retraining
rows = []
for name, d in scores.items():
    for k, v in d.items():
        rows.append(pd.DataFrame({"model": name, "set": k, "pos": np.arange(len(v)), "score": v}))
pd.concat(rows).to_parquet(OUT / f"scores_mask{args.mask}{SUF}.parquet")


def effect(x, y, fpr):
    """x, y: model names. effect = [x(new)-x(old)] - [y(new)-y(old)]."""
    s = lambda k: {"A": scores[x][k], "B": scores[y][k]}
    return did_effect(s("calib"), s("old_test"), s("new_test"), fpr=fpr, n_boot=args.n_boot, seed=0)


res = {"mask": args.mask, "models": log, "missing_recall_mirrors": missing_recall, "effects": {}, "recall": {}}
for fpr in (0.01, 0.001):
    key = f"fpr{fpr}"
    res["effects"][key] = {
        "A_vs_B": {r: effect(f"A{r}", f"B{r}", fpr) for r in (1, 2, 3)},
        "pos_vs_B_rep1": effect("P1", "B1", fpr),
        "negative_control_A_vs_A": {f"A{i}_vs_A{j}": effect(f"A{i}", f"A{j}", fpr) for i, j in ((1, 2), (1, 3), (2, 3))},
    }
for name in scores:
    thr = {f: calibrate_threshold(scores[name]["calib"], f) for f in (0.01, 0.001)}
    res["recall"][name] = {f"thr{f}": {p: float(np.mean(scores[name][f"recall_{p}"] > thr[f])) for p in ("old", "new")}
                           for f in thr}

# ---- verdict, exactly as written in READING_RULES.md (FPR effect at 1% is primary)
prim = res["effects"]["fpr0.01"]
ci = {r: prim["A_vs_B"][r]["effect"]["fpr"] for r in (1, 2, 3)}      # (estimate, lo, hi)
pos = prim["pos_vs_B_rep1"]["effect"]["fpr"]
pos_ok = bool(pos[1] > 0 and pos[0] > ci[1][0])
cutoff = all(ci[r][1] > 0 for r in ci)
within = all(ci[r][1] >= -0.005 and ci[r][2] <= 0.005 for r in ci)
verdict = "cutoff effect" if cutoff else ("no practically important effect" if (within and pos_ok) else "inconclusive")
res["verdict"] = {"fpr_effect_1pct_by_replicate": {r: [float(x) for x in ci[r]] for r in ci}, "positive_control": [float(x) for x in pos],
                  "positive_control_worked": pos_ok, "all_three_above_zero": cutoff, "all_three_within_0.5pp": within, "verdict": verdict}


def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o


json.dump(clean(res), open(OUT / f"results_mask{args.mask}{SUF}.json", "w"), indent=1)
print("\n=== FPR at 1% threshold (effect = [A(new)-A(old)] - [B(new)-B(old)]) ===")
for r in (1, 2, 3):
    c = prim["A_vs_B"][r]["cells"]; e = ci[r]
    print(f"rep {r}: A old {c['A']['fpr_old']:.4f} new {c['A']['fpr_new']:.4f} | B old {c['B']['fpr_old']:.4f} new {c['B']['fpr_new']:.4f} | effect {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")
print(f"positive control (2000-05 vs B rep1): {pos[0]:+.4f} [{pos[1]:+.4f}, {pos[2]:+.4f}]  worked={pos_ok}")
print("verdict:", verdict)
