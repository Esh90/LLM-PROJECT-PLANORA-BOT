#!/usr/bin/env bash
# Launch queued Kaggle GPU kernels whenever fewer than 2 of ours are running (Kaggle's limit).
# Usage: bash scripts/gpu_queue.sh slug1 slug2 ...   (kernel folders under notebooks/)
# Authors: Esha Shabbir (453839), Abeera Amir (468332), Uswa Khan (454092). CS 417 Semester Project.
cd "$(dirname "$0")/.." || exit 1
queue=("$@")
watch=(urdu-qwen-04-cpt-mix-b urdu-qwen-05-cpt-vocab "${queue[@]}")
while [ ${#queue[@]} -gt 0 ]; do
  running=0
  for k in "${watch[@]}"; do
    s=$(kaggle kernels status "eshashabbir2004/$k" 2>&1)
    case "$s" in *RUNNING*|*QUEUED*) running=$((running + 1));; esac
  done
  if [ $running -lt 2 ]; then
    next=${queue[0]}
    out=$(cd "notebooks/$next" && kaggle kernels push -p . --accelerator NvidiaTeslaT4 2>&1 | tail -1)
    echo "$(date '+%H:%M') launched $next: $out"
    case "$out" in *successfully*) queue=("${queue[@]:1}");; esac
    sleep 60
  fi
  sleep 120
done
echo "queue empty"
