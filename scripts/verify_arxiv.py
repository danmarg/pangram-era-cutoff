"""Step 2 checks on open-index/open-arxiv (2000-2021): counts, year semantics, revisions.

Usage: python scripts/verify_arxiv.py [raw_dir] [out_csv]
Reads only id, categories, abstract, versions, update_date from each shard.
"""
from __future__ import annotations

import json
import sys
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "data/verify_arxiv_by_year.csv")
CUTOFF = pd.Timestamp("2022-11-01", tz="UTC")  # upstream PRE_CHATGPT_CUTOFF
MIN_WORDS = 50  # upstream 01_build_pool.py
PHYSICS = {"hep-ph", "hep-th", "hep-ex", "hep-lat", "cond-mat", "astro-ph", "gr-qc", "nucl-th", "nucl-ex", "quant-ph"}
COLS = ["id", "categories", "abstract", "versions", "update_date"]


def parse_versions(s):
    """Return (v1_created, last_created, n_versions) as UTC Timestamps, or (NaT, NaT, 0)."""
    try:
        vs = json.loads(s)
        ts = [pd.Timestamp(parsedate_to_datetime(v["created"])).tz_convert("UTC") for v in vs]
        return min(ts), max(ts), len(ts)
    except Exception:
        return pd.NaT, pd.NaT, 0


rows = []
for f in sorted(RAW.glob("data/*/*.parquet")):
    year = int(f.parent.name)
    df = pq.read_table(f, columns=COLS).to_pandas()
    pv = df["versions"].map(parse_versions)
    df["v1"] = pv.map(lambda t: t[0])
    df["last"] = pv.map(lambda t: t[1])
    df["nver"] = pv.map(lambda t: t[2])
    df["upd"] = pd.to_datetime(df["update_date"], utc=True, errors="coerce")
    ab = df["abstract"].fillna("").str.split().str.len()
    prim = df["categories"].fillna("").str.split().str[0].str.split(".").str[0]
    df["ok_len"] = ab >= MIN_WORDS
    df["physics"] = prim.isin(PHYSICS)
    df["shard_year"] = year
    # id prefix YYMM (new-style ids only; old-style like hep-th/9901001 have no YYMM prefix here)
    df["v1_year"] = df["v1"].dt.year
    df["rev_after"] = df["last"] >= CUTOFF
    df["upd_after"] = df["upd"] >= CUTOFF
    rows.append(df.drop(columns=["abstract", "versions", "categories", "update_date"]))

d = pd.concat(rows, ignore_index=True)
d["v1_eq_shard"] = d["v1_year"] == d["shard_year"]
d["no_ver"] = d["nver"] == 0
d["multi"] = d["nver"] > 1
d["len_ok_phys"] = d["ok_len"] & d["physics"]
d["len_ok_clean"] = d["ok_len"] & ~d["rev_after"]
g = d.groupby("shard_year")
out = pd.DataFrame({
    "papers": g.size(),
    "len_ok": g["ok_len"].sum(),
    "len_ok_physics_frac": g["len_ok_phys"].sum() / g["ok_len"].sum(),
    "v1_year_eq_shard": g["v1_eq_shard"].mean(),
    "no_versions_parsed": g["no_ver"].mean(),
    "multi_version": g["multi"].mean(),
    "version_after_cutoff": g["rev_after"].mean(),
    "update_date_after_cutoff": g["upd_after"].mean(),
    "len_ok_and_no_rev_after": g["len_ok_clean"].sum(),
})
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT)
pd.set_option("display.width", 200)
print(out.round(3).to_string())
