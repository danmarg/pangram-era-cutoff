"""Usage: build_splits_years.py [seed n_per_year outdir]  (defaults: BoW preview, 20260103, 10000, data/splits_years)
Year-by-year test sets for the dose-response preview: 10,000 human abstracts per year for 2018-2021, field x length
matched to the pilot's reference mix, drawn from papers no earlier split used (pilot or replication). Seed 20260103."""
import json, sys, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from era_cutoff.pool import eligible
from era_cutoff.splits import Config, Sampler, add_cells, reference_shares, validate

if len(sys.argv) not in (1, 4): sys.exit('usage: build_splits_years.py [seed n_per_year outdir]')
SEED, N, YEARS = (int(sys.argv[1]), int(sys.argv[2]), (2018, 2019, 2020, 2021)) if len(sys.argv) > 2 else (20260103, 10_000, (2018, 2019, 2020, 2021))
OUTDIR = sys.argv[3] if len(sys.argv) > 3 else "data/splits_years"
pool = eligible(pd.read_parquet("data/pool_all.parquet"))
edges = tuple(json.load(open("data/splits/manifest.json"))["length_bin_edges"])
p = add_cells(pool, edges); ref = reference_shares(p, Config().ref_years)
used = set(pd.read_parquet("data/splits/assignments.parquet").id) | set(pd.read_parquet("data/splits_rep13/assignments.parquet").id)
if OUTDIR != "data/splits_years": used |= set(pd.read_parquet("data/splits_years/assignments.parquet").id)
smp = Sampler(p[~p.id.isin(used)], ref, SEED)
rows = [("year_test", 0, i, False) for y in YEARS for i in smp.take(y, N)]
a = pd.DataFrame(rows, columns=["role", "replicate", "id", "recall"]).merge(
    p[["id", "year", "field_g", "len_bin", "cell", "n_words", "text_hash"]], on="id", how="left")
assert not set(a.id) & used and not a.id.duplicated().any()
share = a.groupby("cell").size().reindex(ref.index, fill_value=0) / len(a)
print("max |cell share - reference| =", round(float((share - ref).abs().max()), 4))
print(a.groupby("year").agg(n=("id", "size"), words=("n_words", "mean")).round(1).to_string())
os.makedirs(OUTDIR, exist_ok=True); a.to_parquet(f"{OUTDIR}/assignments.parquet")
