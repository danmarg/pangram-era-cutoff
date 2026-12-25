"""Build the year-based, field/length-matched splits from the cached pool (data/pool_all.parquet)."""
import json, sys
sys.path.insert(0, ".")
import pandas as pd
from era_cutoff.pool import eligible
from era_cutoff.splits import Config, build_splits, validate

pool = eligible(pd.read_parquet("data/pool_all.parquet"))
cfg = Config()
a, man, ref = build_splits(pool, cfg)
validate(a, pool, cfg, ref)
import os; os.makedirs("data/splits", exist_ok=True)
a.to_parquet("data/splits/assignments.parquet")
json.dump(man, open("data/splits/manifest.json", "w"), indent=1)
print("eligible pool:", len(pool), "| length-bin edges (words):", man["length_bin_edges"])
print("reference cell shares:\n", pd.Series(man["reference_shares"]).round(3).to_string())
print("\nset sizes:", man["set_sizes"])
u = a.drop_duplicates("id")
print("unique documents selected:", len(u))
for r in (1, 2, 3):
    g = a[a.replicate == r]
    print(f"replicate {r}: unique docs needing a mirror = {g.id.nunique()}")
print("positive control docs:", a[a.role.str.endswith('_pos')].id.nunique(), "| recall docs:", int(a.recall.sum()))
print("\nfield share by set (should be ~equal):")
print(a.groupby(["role"]).apply(lambda g: g.field_g.value_counts(normalize=True)).unstack().round(3).to_string())
print("\nmean n_words by set:"); print(a.groupby("role").n_words.mean().round(1).to_string())
print("\nraw pool mean n_words 2016-17 / 2021:", pool[pool.year.isin([2016,2017])].n_words.mean().round(1), pool[pool.year==2021].n_words.mean().round(1))
