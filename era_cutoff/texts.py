"""Fetch abstract text for selected paper ids from the raw shards."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .pool import clean_abstract


def fetch_texts(raw_dir, id_year: pd.Series) -> dict:
    """id_year: Series indexed by arXiv id with the shard year as value. Returns {id: cleaned abstract}."""
    out = {}
    for y, ids in id_year.groupby(id_year).groups.items():
        want = set(ids)
        for f in sorted(Path(raw_dir).glob(f"data/{y}/*.parquet")):
            t = pq.read_table(f, columns=["id", "abstract"]).to_pandas()
            t = t[t["id"].isin(want)]
            out.update(zip(t["id"], t["abstract"].map(clean_abstract)))
    missing = set(id_year.index) - set(out)
    if missing:
        raise KeyError(f"{len(missing)} ids not found, e.g. {sorted(missing)[:3]}")
    return out


def fetch_meta(raw_dir, id_year: pd.Series) -> pd.DataFrame:
    """Title and full category string for the given ids (indexed by id)."""
    parts = []
    for y, ids in id_year.groupby(id_year).groups.items():
        want = set(ids)
        for f in sorted(Path(raw_dir).glob(f"data/{y}/*.parquet")):
            t = pq.read_table(f, columns=["id", "title", "categories"]).to_pandas()
            parts.append(t[t["id"].isin(want)])
    m = pd.concat(parts).set_index("id")
    return m[~m.index.duplicated(keep="first")]   # a few ids appear in two shards
