#!/usr/bin/env bash
# Put the archived splits and mirrors where the scripts expect them (data/...), so everything can be re-run without API spend.
# Archived results are kept in archive/results and archive/neural_runs and are NOT copied, so re-runs cannot overwrite them.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p data/mirrors
for s in splits splits_rep13 splits_years splits_years20k; do
  [ -d archive/splits/$s ] && [ -n "$(ls -A archive/splits/$s)" ] || { echo "missing archive/splits/$s" >&2; exit 1; }
  mkdir -p data/$s; cp archive/splits/$s/* data/$s/
done
gunzip -c archive/mirrors/fresh.jsonl.gz > data/mirrors/fresh.jsonl; cp archive/mirrors/rejected.jsonl data/mirrors/
echo "restored splits and mirrors into data/"
