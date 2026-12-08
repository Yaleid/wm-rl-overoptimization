#!/bin/bash
# usage: bash job_pairs.sh <gpu>   side-by-side dream vs real videos (beats 1 and 3)
source $PROJ/env.sh; cd $PROJ/RLinf && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=$1
python $PROJ/scripts_v4/s11_pairs.py --tasks 1 5 0 8 9 --n-fs 6 --n-ts 3 --n-ff 2 --out $PROJ/results/pairs \
  && echo "[$(date)] JOB pairs done" || echo "[$(date)] JOB pairs FAILED"
