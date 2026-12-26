#!/bin/bash
# one-screen summary: queue, finished runs, failed slurm logs, disk
cd "$(cd "$(dirname "$0")/.." && pwd)"
echo "queue: $(squeue -u $USER -h -t R | wc -l) running, $(squeue -u $USER -h -t PD | wc -l) pending"
echo "done: $(ls runs/*/results.json 2>/dev/null | wc -l) results, $(ls runs/*/diagnose.json 2>/dev/null | wc -l) diagnose, $(ls runs/*/knn_rt.json 2>/dev/null | wc -l) knn_rt"
q=$(squeue -u $USER -h -o %j)
for f in $(grep -l -E "Traceback|Error|error:" runs/slurm/*.out 2>/dev/null); do
  n=$(basename $f | sed 's/-[0-9]*\.out$//')
  echo "$q" | grep -qx "$n" && continue
  echo "FAILED $f: $(grep -E "Error|error:" $f | tail -1 | cut -c1-200)"
done
echo "project: $(du -sh data runs 2>/dev/null | tr '\n' ' ')"
