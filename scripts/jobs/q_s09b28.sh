#!/bin/bash
source $PROJ/env.sh; cd $PROJ
G=${1:-0}
for d in results/rl_eval/rl_t01_lr3.00e-4/step0[1-8]0/dream; do
  echo "[$(date)] s09b $d"
  CUDA_VISIBLE_DEVICES=$G python scripts_v5/s09b_replay_rm.py --dream-dir $d || echo "FAILED $d"
done
echo "[$(date)] s09b E28 done"
