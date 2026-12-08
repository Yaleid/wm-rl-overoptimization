#!/bin/bash
cd $PROJ
STEPS="50 60 70 80" bash scripts_v5/jobs/job_evalckpt.sh 5 1 rl_t01_lr3.00e-4 none
echo "[$(date)] g5 done"
