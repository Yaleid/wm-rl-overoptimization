#!/bin/bash
# usage: bash job_d6.sh <gpu> <task> [...]   D6: replay + reward model on real frames (resumable)
source $PROJ/env.sh; cd $PROJ/RLinf && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$1; shift; V=$PROJ/scripts_v4
for t in "$@"; do d=$PROJ/results/bon_formal/task$(printf %02d $t)
  for try in 1 2 3; do python $V/s09b_replay_rm.py --dream-dir $d && break; sleep 300; done
  echo "[$(date)] JOB d6 task $t: $(cat $d/replay_rm.jsonl 2>/dev/null | wc -l) lines"
done
