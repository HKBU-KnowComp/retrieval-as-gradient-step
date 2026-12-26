#!/bin/bash
# keeps up to 16 of our jobs queued until every listed group is submitted
cd "$(cd "$(dirname "$0")/.." && pwd)"
source .venv/bin/activate
while true; do
  python scripts/launch.py "$@" --max_jobs 16 >> runs/slurm/fill_queue.log 2>&1
  sleep 600
done
