#!/usr/bin/env bash
# CPU part of the study: tests, split builders, all bag-of-words runs, features, scenario and sensitivity. Needs data/raw
# (python scripts/download_data.py) and data/mirrors/fresh.jsonl (scripts/restore_archive.sh, or regenerate for about $13).
# About 1.5 hours on 4 cores / 8 GB RAM. The neural runs need a GPU: see README "Reproducing the neural runs".
set -euo pipefail
cd "$(dirname "$0")/.."; source env.sh
PY=.venv/bin/python
$PY -m pytest -q tests
$PY scripts/rebuild_pool.py                                   # eligible-paper index (data/pool_all.parquet)
$PY scripts/build_splits.py                                   # pilot splits, seed 20260101
$PY scripts/build_splits_rep13.py                             # replication splits, seed 20260102
$PY scripts/build_splits_years.py                             # BoW year preview sets, seed 20260103
$PY scripts/build_splits_years.py 20260104 20000 data/splits_years20k   # neural year sets
for m in on off; do
  $PY scripts/run_pilot.py --mask $m; $PY scripts/run_rep13.py --mask $m; $PY scripts/run_years.py --mask $m
done
$PY scripts/top_features.py                                   # exploratory
# neural: run scripts/train_neural.py on a GPU (README), copy runs/ back, then:
# $PY scripts/analyze_neural.py --mask on; $PY scripts/analyze_neural.py --mask off; $PY scripts/scenario.py
# $PY scripts/sensitivity_update_date.py; $PY scripts/run_pilot.py --mask on --exclude-updated
