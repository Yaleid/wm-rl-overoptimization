#!/bin/bash
cd $PROJ
EV=results/rl_eval/rl_t01_lr3.00e-4
bash scripts_v5/jobs/job_closedonly.sh 0 1 rl_t01_lr3.00e-4 "10 20 30 40 50 60 70 80"
echo "[$(date)] closed all done; dreams 10-40"
STEPS="10 20 30 40" bash scripts_v5/jobs/job_evalckpt.sh 0 1 rl_t01_lr3.00e-4 none
until [ "$(ls $EV/step0[1-8]0/dream.done 2>/dev/null | wc -l)" -ge 8 ]; do sleep 600; done
echo "[$(date)] all 8 dreams done; s09b"
bash scripts_v5/jobs/q_s09b28.sh 0
echo "[$(date)] s09b done; greedy"
bash scripts_v5/jobs/job_greedy.sh 0
echo "[$(date)] all done"
