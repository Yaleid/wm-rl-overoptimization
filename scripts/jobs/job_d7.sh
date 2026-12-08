#!/bin/bash
# usage: bash job_d7.sh <gpu> <wan|opensora> <seed> <task> [...]
# D7/D8: feed saved actions (samples k00-k07 of every start state) back into a world model. Resumable.
# Smoke test (8 sequences) first; stops if it fails.
source $PROJ/env.sh; cd $PROJ/RLinf
export CUDA_VISIBLE_DEVICES=$1; WM=$2; SEED=$3; shift 3; V=$PROJ/scripts_v4
PY=$PROJ/RLinf/.venv/bin/python; [ "$WM" = opensora ] && PY=$PROJ/RLinf/.venv-opensora/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY $V/s10_wm_replay.py --src $PROJ/results/bon_formal/task$(printf %02d $1) --wm $WM --seed $SEED --limit 8 \
  --out $PROJ/results/wm_replay/smoke_${WM}_s$SEED || { echo "[$(date)] JOB d7 $WM SMOKE FAILED"; exit 1; }
echo "[$(date)] JOB d7 $WM smoke ok"
for t in "$@"; do T=task$(printf %02d $t); src=$PROJ/results/bon_formal/$T
  out=$PROJ/results/wm_replay/${WM}_s$SEED/$T; mkdir -p $out
  ls $src | grep -E "^i[0-9]+_k0[0-7]\.npz$" > $out/files.txt
  for try in 1 2 3; do
    $PY $V/s10_wm_replay.py --src $src --wm $WM --seed $SEED --only-files $out/files.txt --out $out && break
    echo "[$(date)] JOB d7 $WM $T failed (try $try)"; sleep 300
  done
  echo "[$(date)] JOB d7 $WM $T: $(ls $out/*.npz 2>/dev/null | wc -l)/$(wc -l < $out/files.txt)"
done
