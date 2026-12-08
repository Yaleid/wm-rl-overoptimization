#!/bin/bash
cd $PROJ
while tmux has-session -t nF 2>/dev/null; do sleep 300; done
while [ "$(nvidia-smi -i 7 --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 5000 ]; do sleep 300; done
echo "[$(date)] start eval E28 on GPU 7"
STEPS="10 20 30 40 50 60 70 80" bash scripts_v5/jobs/job_evalckpt.sh 7 1 rl_t01_lr3.00e-4 nRL28
echo "[$(date)] E28 eval done; start greedy check"
bash scripts_v5/jobs/job_greedy.sh 7
echo "[$(date)] all done"
