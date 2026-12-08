#!/bin/bash
cd $PROJ
echo "[$(date)] start E28 eval on GPU 0"
STEPS="10 20 30 40 50 60 70 80" bash scripts_v5/jobs/job_evalckpt.sh 0 1 rl_t01_lr3.00e-4 none
echo "[$(date)] E28 eval done; s09b"
bash scripts_v5/jobs/q_s09b28.sh 0
echo "[$(date)] s09b done; greedy"
bash scripts_v5/jobs/job_greedy.sh 0
echo "[$(date)] all done"
