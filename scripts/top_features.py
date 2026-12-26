"""Step 8 (exploratory): which features push 2021 human text toward "AI" in A but not in B?
Refits A_r, B_r (mask on, same data as the pilot; deterministic) and decomposes each model's mean score shift
(new_test minus old_test) into per-feature contributions coef_j * (mean tfidf_j[new] - mean tfidf_j[old]).
Output: data/results/top_features.json
"""
import json, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from era_cutoff.detector import fit, normalize
from era_cutoff.texts import fetch_texts

a = pd.read_parquet("data/splits/assignments.parquet")
mirrors = {}
for l in open("data/mirrors/fresh.jsonl"):
    r = json.loads(l); mirrors[r["source_id"]] = r["text"]
texts = fetch_texts("data/raw", a.drop_duplicates("id").set_index("id")["year"])
ids = lambda role, rep: a[(a.role == role) & (a.replicate == rep)].sort_values("id").id.tolist()
def pairs(role, rep):
    k = [i for i in ids(role, rep) if i in mirrors]
    return [texts[i] for i in k], [mirrors[i] for i in k]
old = [texts[i] for i in ids("old_test", 0)]; new = [texts[i] for i in ids("new_test", 0)]

contrib = {}   # model -> Series(feature -> contribution to mean shift)
tot = {}
for r in (1, 2, 3):
    for m in "AB":
        th, ta = pairs(f"train_{m}", r); dh, da = pairs(f"dev_{m}", r)
        det = fit(th, ta, dh, da, mask_digits=True)
        names = np.array(det.features.get_feature_names_out())
        Xo = det.features.transform(normalize(old, True)); Xn = det.features.transform(normalize(new, True))
        d = np.asarray(Xn.mean(0)).ravel() - np.asarray(Xo.mean(0)).ravel()
        c = det.clf.coef_.ravel() * d
        contrib[f"{m}{r}"] = pd.Series(c, index=names)
        isw = np.char.startswith(names.astype(str), "word__")
        tot[f"{m}{r}"] = {"total_shift": float(c.sum()), "word": float(c[isw].sum()), "char": float(c[~isw].sum()), "C": det.C}
        print(m, r, tot[f"{m}{r}"], flush=True)

A = pd.concat([contrib[f"A{r}"] for r in (1, 2, 3)], axis=1).fillna(0)
B = pd.concat([contrib[f"B{r}"] for r in (1, 2, 3)], axis=1).fillna(0)
A.columns = B.columns = [1, 2, 3]
diff = (A.reindex(A.index.union(B.index)).fillna(0) - B.reindex(A.index.union(B.index)).fillna(0))
mean = diff.mean(1); consistent = (np.sign(diff).nunique(axis=1) == 1)
out = diff.assign(mean=mean, consistent=consistent).sort_values("mean", ascending=False)
out.to_parquet("data/results/feature_diff.parquet")
json.dump({"totals": tot,
           "top_A_over_B": out.head(60).reset_index().rename(columns={"index": "feature"}).to_dict("records"),
           "top_B_over_A": out.tail(30).reset_index().rename(columns={"index": "feature"}).to_dict("records")},
          open("data/results/top_features.json", "w"), indent=1, default=float)
