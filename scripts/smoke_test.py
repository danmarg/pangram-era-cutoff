"""Step 5: end-to-end plumbing check on ~500 pairs, using ONLY mirrors that already exist (no API spend).

Not a result: tiny models, training pairs are not field/length matched. The human calibration/old/new sets are
drawn from papers that are in NEITHER the real splits NOR the training pairs, so the real test sets stay unscored.
"""
import sys, time, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd, pyarrow.parquet as pq, glob
from era_cutoff.pool import eligible
from era_cutoff.splits import Config, add_cells, reference_shares, Sampler
from era_cutoff.detector import fit, peak_rss_gb
from era_cutoff.texts import fetch_texts
from era_cutoff.analysis import did_effect

t0 = time.time()
rng = np.random.default_rng(0)
pool = eligible(pd.read_parquet("data/pool_all.parquet"))
real = pd.read_parquet("data/splits/assignments.parquet")

# --- existing fresh mirrors of arXiv abstracts -> our arXiv ids via text hash
hum = pd.concat([pq.read_table(f"data/wb/splits_v2/{s}.parquet", columns=["id", "domain", "text_sha256_16", "meta_json"],
                               filters=[("domain", "=", "scientific")]).to_pandas() for s in ["train", "dev", "golden", "mining"]])
mir = pd.concat([pq.read_table(f, columns=["source_id", "domain", "mode", "text"]).to_pandas()
                 for f in sorted(glob.glob("data/wb/mirrors_v2/*.parquet"))])
mir = mir[(mir.domain == "scientific") & (mir["mode"] == "fresh")].drop_duplicates("source_id")
m = mir.merge(hum[["id", "text_sha256_16"]], left_on="source_id", right_on="id").merge(
    pool[["id", "year", "text_hash"]].rename(columns={"id": "arxiv_id"}), left_on="text_sha256_16", right_on="text_hash")
m = m[(m.year >= 2010) & (~m.arxiv_id.isin(real.id))].reset_index(drop=True)   # keep real-split papers out
print(f"usable existing fresh mirrors (eligible, not in real splits): {len(m)}; 2010-17: {(m.year<=2017).sum()}")

def pick(df, n, exclude):
    df = df[~df.arxiv_id.isin(exclude)]
    return df.sample(n=min(n, len(df)), random_state=int(rng.integers(1e9)))
A_all = pick(m[m.year <= 2017], 600, set()); used = set(A_all.arxiv_id)
B_all = pick(m[m.year >= 2014], 600, used); used |= set(B_all.arxiv_id)
sets = {"A": (A_all.iloc[:500], A_all.iloc[500:]), "B": (B_all.iloc[:500], B_all.iloc[500:])}
print({k: (len(v[0]), len(v[1])) for k, v in sets.items()})

# --- smoke human sets, matched to the real reference mix, from papers not used anywhere else
cfg = Config(); edges = tuple(json.load(open("data/splits/manifest.json"))["length_bin_edges"])
p = add_cells(pool, edges); ref = reference_shares(p, cfg.ref_years)
p = p[~p.id.isin(set(real.id) | used)]
smp = Sampler(p, ref, seed=99)
hs = {"cal": [i for y in (2016, 2017) for i in smp.take(y, 500)],
      "old": [i for y in (2016, 2017) for i in smp.take(y, 500)],
      "new": smp.take(2021, 1000)}
need = pd.concat([A_all[["arxiv_id", "year"]], B_all[["arxiv_id", "year"]]] +
                 [pool.set_index("id").loc[v, ["year"]].reset_index().rename(columns={"id": "arxiv_id"}) for v in hs.values()])
txt = fetch_texts("data/raw", need.drop_duplicates("arxiv_id").set_index("arxiv_id")["year"])
H = lambda ids: [txt[i] for i in ids]

for mask in (True, False):
    models = {}
    for name, (tr, dv) in sets.items():
        det = fit(H(tr.arxiv_id), tr.text.tolist(), H(dv.arxiv_id), dv.text.tolist(), mask_digits=mask,
                  max_word_features=50_000, max_char_features=50_000)
        models[name] = det
        best = max(det.dev_table, key=lambda r: r["dev_auc"])
        print(f"[mask={mask}] model {name}: C={det.C} dev_auc={best['dev_auc']:.3f} peak_rss={peak_rss_gb():.2f} GB")
    sc = {k: {n: models[n].score(H(ids)) for n in "AB"} for k, ids in hs.items()}
    assert all(np.isfinite(v).all() for d in sc.values() for v in d.values())
    r = did_effect(sc["cal"], sc["old"], sc["new"], fpr=0.01, n_boot=200, seed=0)
    c = r["cells"]
    print(f"[mask={mask}] FPR@1%: A old {c['A']['fpr_old']:.3f} new {c['A']['fpr_new']:.3f} | B old {c['B']['fpr_old']:.3f} new {c['B']['fpr_new']:.3f}")
    print(f"[mask={mask}] FPR effect {r['effect']['fpr'][0]:+.4f} [{r['effect']['fpr'][1]:+.4f}, {r['effect']['fpr'][2]:+.4f}]  (plumbing only)")
print(f"done in {time.time()-t0:.0f}s, peak RSS {peak_rss_gb():.2f} GB")
