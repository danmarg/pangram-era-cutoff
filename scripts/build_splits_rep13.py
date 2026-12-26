"""Replication splits ("Reuse" design). Writes data/splits_rep13/.
  A' = human text 2006-2013, B' = 2010-2017 (B' IS the pilot's A: same documents, same mirrors).
  A' = pilot A's 2010-2013 documents + new 2006-2009 documents (1,000/yr train, 100/yr dev, per replicate).
  Calibration / old test: 2012-13, new test: 2017; drawn from papers the pilot never used.
Same length-bin edges and reference mix as the pilot. No positive control. Seed 20260102.
"""
import json, sys, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from era_cutoff.pool import eligible
from era_cutoff.splits import Config, Sampler, add_cells, reference_shares, split_even, subsample_matched, validate

SEED = 20260102
pool = eligible(pd.read_parquet("data/pool_all.parquet"))
pil_a = pd.read_parquet("data/splits/assignments.parquet")
pil_man = json.load(open("data/splits/manifest.json"))
edges = tuple(pil_man["length_bin_edges"])
base = Config()
cfg = Config(seed=SEED, a_years=tuple(range(2006, 2014)), b_years=tuple(range(2010, 2018)), old_years=(2012, 2013),
             new_years=(2017,), pos_years=(2000,), pos_n=0, pos_dev_per_year=0, edges=edges)
p = add_cells(pool, edges)
ref = reference_shares(p, base.ref_years)                      # identical to the pilot's reference mix
fresh = p[~p.id.isin(set(pil_a.id))]                           # never used by the pilot in any role
smp = Sampler(fresh, ref, SEED)
rng = np.random.default_rng(SEED + 1)
draw = lambda yn: [i for y, n in yn.items() for i in smp.take(y, n)]
rows = []
add = lambda role, rep, ids, recall=False: rows.extend((role, rep, i, recall) for i in ids)

add("calib", 0, draw(split_even(cfg.n_calib, cfg.old_years)))
old = draw(split_even(cfg.n_old_test, cfg.old_years)); new = draw(split_even(cfg.n_new_test, cfg.new_years))
pb = p.set_index("id")
orc, nrc = (set(subsample_matched(x, pb, cfg.n_recall_docs, ref, rng)) for x in (old, new))
rows.extend(("old_test", 0, i, i in orc) for i in old); rows.extend(("new_test", 0, i, i in nrc) for i in new)

for r in (1, 2, 3):
    for kind, n in (("train", cfg.n_train_per_year), ("dev", cfg.n_dev_per_year)):
        pil = pil_a[(pil_a.role == f"{kind}_A") & (pil_a.replicate == r)]          # pilot A_r = B'_r (2010-2017)
        early = draw({y: n for y in range(2006, 2010)})                              # new, A' only
        add(f"{kind}_B", r, pil.id.tolist())
        add(f"{kind}_A", r, early + pil[pil.year <= 2013].id.tolist())

a = pd.DataFrame(rows, columns=["role", "replicate", "id", "recall"]).merge(
    p[["id", "year", "field_g", "len_bin", "cell", "n_words", "text_hash"]], on="id", how="left")
validate(a, pool, cfg, ref)
os.makedirs("data/splits_rep13", exist_ok=True)
a.to_parquet("data/splits_rep13/assignments.parquet")
man = {"config": cfg.__dict__ | {"seed": SEED}, "length_bin_edges": list(edges), "design": "reuse",
       "set_sizes": {f"{r}/{k}": int(v) for (r, k), v in a.groupby(["role", "replicate"]).size().items()}}
json.dump(man, open("data/splits_rep13/manifest.json", "w"), indent=1, default=list)
print("set sizes:", man["set_sizes"])
have = set(json.loads(l)["source_id"] for l in open("data/mirrors/fresh.jsonl"))
u = a.drop_duplicates("id"); need = u[(~u.role.isin(["calib", "old_test", "new_test"])) | u.recall]
miss = need[~need.id.isin(have)]
print("unique docs:", len(u), "| need mirror:", len(need), "| missing:", len(miss))
print(miss.groupby("year").size().to_string())
print(a.groupby("role").year.agg(["min", "max"]).to_string())
print("field mix by role:\n", a.groupby("role").field_g.value_counts(normalize=True).unstack().round(3).to_string())
