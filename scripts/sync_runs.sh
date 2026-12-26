#!/usr/bin/env bash
# Pull finished neural runs (scores, run.json, DONE marker) and queue status from the GPU VM into ./runs; safe to repeat.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p runs
ssh gcpl4 'cd pangram && tar cf - $(ls -d runs/*/scores.parquet runs/*/run.json runs/*/DONE queue_status.txt 2>/dev/null)' | tar xf - -C . --transform='s#^queue_status.txt#runs/queue_status.txt#'
