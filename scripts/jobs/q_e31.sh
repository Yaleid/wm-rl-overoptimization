#!/bin/bash
# usage: bash q_e31.sh <gpu> "<steps>"   dreams(200)+replay (job_evalckpt) then s09b, for E31 checkpoints
cd $PROJ
G=$1; STEPS=$2; TAG=rl_t01_lr3.0000e-4; EV=results/rl_eval/$TAG
STEPS="$STEPS" bash scripts_v5/jobs/job_evalckpt.sh $G 1 $TAG none
source env.sh; cd $PROJ
for s in $STEPS; do d=$EV/step$(printf %03d $s)/dream
  [ -f $d/../dream.done ] || { echo "[$(date)] step$s dream not done, skip s09b"; continue; }
  CUDA_VISIBLE_DEVICES=$G python scripts_v5/s09b_replay_rm.py --dream-dir $d || echo "[$(date)] s09b FAILED step$s"
  echo "[$(date)] step$s s09b lines: $(wc -l < $d/replay_rm.jsonl)"
done
echo "[$(date)] q_e31 $STEPS done"
