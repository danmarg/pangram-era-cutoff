#!/usr/bin/env bash
# Run on the GPU machine from the repo root: all 12 neural runs one after another (about 22 min each on one NVIDIA L4).
# Each run resumes from its checkpoint and is retried up to 3 times; finished runs are skipped. Status lines go to queue_status.txt.
cd "$(dirname "$0")/.."; export PYTHONUNBUFFERED=1
for spec in E1:on L1:on E2:on L2:on E3:on L3:on E1:off L1:off E2:off L2:off E3:off L3:off; do
  arm=${spec:0:1}; rep=${spec:1:1}; mask=${spec#*:}; name=${arm}${rep}_${mask}
  for attempt in 1 2 3; do
    [ -e runs/$name/DONE ] && break
    .venv/bin/python scripts/train_neural.py --arm $arm --rep $rep --mask $mask --out runs/$name >> runs_$name.log 2>&1
  done
  echo "$(date +%T) $name $( [ -e runs/$name/DONE ] && echo done || echo FAILED )" >> queue_status.txt
done
echo "$(date +%T) QUEUE FINISHED" >> queue_status.txt
