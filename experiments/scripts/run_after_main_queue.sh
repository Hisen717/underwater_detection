#!/bin/bash
set -euo pipefail

WORK=.
cd "$WORK"
mkdir -p experiments/logs experiments/artifacts

MAIN_PID_FILE=experiments/logs/main_multiseed_formal.pid

echo "[QUEUE] started at $(date)"
if [ -f "$MAIN_PID_FILE" ]; then
  MAIN_PID=$(cat "$MAIN_PID_FILE")
  if kill -0 "$MAIN_PID" 2>/dev/null; then
    echo "[QUEUE] waiting for main_multiseed PID=$MAIN_PID"
    while kill -0 "$MAIN_PID" 2>/dev/null; do
      date
      nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
      sleep 300
    done
    echo "[QUEUE] main_multiseed PID=$MAIN_PID finished at $(date)"
  else
    echo "[QUEUE] main PID file exists but PID=$MAIN_PID is not running"
  fi
else
  echo "[QUEUE] no main PID file found; continuing"
fi

python experiments/scripts/record_environment.py \
  > experiments/logs/environment_record.log 2>&1

python experiments/scripts/run_main_multiseed.py --kind aggregate \
  > experiments/logs/main_multiseed_aggregate_after_queue.log 2>&1

python experiments/scripts/run_matched_clahe.py --seeds 0 1 2 --epochs 100 --batch 16 \
  > experiments/logs/matched_clahe_dcn.log 2>&1

python experiments/scripts/run_revision_suite.py --suite full --seeds 0 1 2 --epochs 100 --batch 16 \
  > experiments/logs/revision_suite_full.log 2>&1

python experiments/scripts/benchmark_inference.py \
  > experiments/logs/inference_benchmark.log 2>&1

echo "[QUEUE] completed at $(date)"
