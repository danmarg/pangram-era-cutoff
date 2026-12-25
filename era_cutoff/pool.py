"""Eligible-paper index built from the open-arxiv shards (no abstract text kept, to save memory)."""
from __future__ import annotations

import hashlib
import json
import re
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

# Upstream constants (01_build_pool.py @ 5558cb8)
MIN_WORDS, MAX_WORDS = 50, 1500
EN_MIN = 0.15  # English-only for now: drops ~0.02% of papers (French/German/etc. and a few formula-only abstracts)
CUTOFF = pd.Timestamp("2022-11-01", tz="UTC")  # exclude any paper with a version created on/after this
PHYSICS = {"hep-ph", "hep-th", "hep-ex", "hep-lat", "cond-mat", "astro-ph", "gr-qc", "nucl-th", "nucl-ex", "quant-ph"}


def clean_abstract(a: str | None) -> str:
    """Same cleaning upstream iter_scientific applies to abstracts."""
    return re.sub(r"\s*\n\s*", " ", a or "").strip()


def text_hash(t: str) -> str:
    """Upstream dedup_hash: lowercase, whitespace-normalised, sha256[:16]."""
    return hashlib.sha256(" ".join(t.lower().split()).encode("utf-8")).hexdigest()[:16]


_EN_STOP = frozenset("the of and a in to is we for that this with are by on as an be it from which at can our not or "
                     "also these such has have been their its both than between using show paper results".split())
_WORD_RE = re.compile(r"[a-z']+")


def english_fraction(text: str) -> float:
    """Share of alphabetic tokens that are common English function words (~0.3 for English prose, ~0 otherwise)."""
    w = _WORD_RE.findall(text.lower())
    return sum(t in _EN_STOP for t in w) / len(w) if w else 0.0


def field_family(categories: str | None) -> str:
    """Upstream field family: first category's prefix, with physics subfields lumped."""
    cats = (categories or "").strip()
    primary = cats.split()[0].split(".")[0] if cats else "other"
    return "physics" if primary in PHYSICS else primary


def _last_version(versions: str | None):
    try:
        return max(pd.Timestamp(parsedate_to_datetime(v["created"])).tz_convert("UTC") for v in json.loads(versions))
    except Exception:
        return pd.NaT


def build_pool(raw_dir: str | Path, years: range) -> pd.DataFrame:
    """One row per paper: id, year (= shard year = arXiv ID year), field, n_words, text_hash, last_version, flags."""
    parts = []
    for y in years:
        for f in sorted(Path(raw_dir).glob(f"data/{y}/*.parquet")):
            t = pq.read_table(f, columns=["id", "categories", "abstract", "versions", "update_date"]).to_pandas()
            ab = t["abstract"].map(clean_abstract)
            parts.append(pd.DataFrame({
                "id": t["id"],
                "year": y,
                "field": t["categories"].map(field_family),
                "n_words": ab.str.split().str.len().astype("int32"),
                "text_hash": ab.map(text_hash),
                "en_frac": ab.map(english_fraction).astype("float32"),
                "last_version": t["versions"].map(_last_version),
                "update_date": pd.to_datetime(t["update_date"], utc=True, errors="coerce"),
                "withdrawn": ab.str.lower().str.contains("withdrawn|has been removed", regex=True),
            }))
    return pd.concat(parts, ignore_index=True)


def eligible(pool: pd.DataFrame) -> pd.DataFrame:
    """Length-filtered, no version on/after CUTOFF, no unparseable version history, not withdrawn, English, no duplicate text/id."""
    p = pool
    ok = (p["n_words"].between(MIN_WORDS, MAX_WORDS) & p["last_version"].notna() & (p["last_version"] < CUTOFF)
          & ~p["withdrawn"] & (p["en_frac"] >= EN_MIN))
    p = p[ok].sort_values("id")
    p = p[~p["text_hash"].duplicated(keep="first") & ~p["id"].duplicated(keep="first")]
    return p.reset_index(drop=True)
