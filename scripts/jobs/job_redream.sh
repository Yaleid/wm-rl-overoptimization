#!/bin/bash
# usage: bash job_redream.sh <gpu> <tag> <step> [<step> ...]
# Beat 7 on RL: re-dream an RL checkpoint's evaluation dreams with OpenSora (same actions, no policy).
# Input  results/rl_eval/<tag>/stepNNN/dream/*.npz (200 per step, from job_evalckpt.sh)
# Output results/wm_replay/opensora_rl/<tag>/stepNNN/  (about 2h per step on one GPU). Resumable.
source $PROJ/env.sh; cd $PROJ/RLinf
G=$1; TAG=$2; shift 2; V=$PROJ/scripts_v5; PY=$PROJ/RLinf/.venv-opensora/bin/python
export CUDA_VISIBLE_DEVICES=$G
for S in "$@"; do
  S3=$(printf %03d $S); SRC=$PROJ/results/rl_eval/$TAG/step$S3/dream; OUT=$PROJ/results/wm_replay/opensora_rl/$TAG/step$S3
  [ -f $SRC/replay.jsonl ] || { echo "[$(date)] JOB redream $TAG step$S3: no evaluated dreams, skipped"; continue; }
  for try in 1 2; do
    $PY $V/s10_wm_replay.py --src $SRC --wm opensora --seed 202 --out $OUT 2>&1 | grep -aE "^batch|source files|Error" && break
    echo "[$(date)] JOB redream step$S3 failed (try $try)"; sleep 120
  done
  echo "[$(date)] JOB redream $TAG step$S3: $(ls $OUT/i*_k*.npz 2>/dev/null | wc -l)/200"
done
echo "[$(date)] JOB redream $TAG finished"
