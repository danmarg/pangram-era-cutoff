#!/usr/bin/env bash
# One command: rebuild splits, train all models, score, and print the results tables from fixed seeds.
# Needs data/raw (open-index/open-arxiv 2000-2021), data/pool_all.parquet (scripts/rebuild_pool.py) and the cached
# mirrors data/mirrors/fresh.jsonl. Mirrors come from paid API calls (scripts/generate_mirrors_or.py), so they are
# reused, not regenerated. Takes about 1 hour on CPU (peak ~1.8 GB per process).
set -euo pipefail
cd "$(dirname "$0")/.."; source env.sh
PY=.venv/bin/python
$PY -m pytest -q tests
$PY scripts/build_splits.py            # pilot splits, seed 20260101
$PY scripts/build_splits_rep13.py      # replication splits, seed 20260102
for m in on off; do $PY scripts/run_pilot.py --mask $m; $PY scripts/run_rep13.py --mask $m; done
$PY scripts/top_features.py            # exploratory
echo "results: data/results/{results,rep13_results}_mask{on,off}.json"
