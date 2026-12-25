import sys; sys.path.insert(0, ".")
from era_cutoff.pool import build_pool
p = build_pool("data/raw", range(2000, 2022)); p.to_parquet("data/pool_all.parquet"); print(len(p), "rows")
