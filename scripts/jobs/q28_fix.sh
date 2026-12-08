#!/bin/bash
cd $PROJ
EV=results/rl_eval/rl_t01_lr3.00e-4
pick(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<11000 {print $1; exit}'; }
for pass in 1 2 3 4; do
  miss=""; for s in 30 40; do [ -f $EV/step0$s/dream.done ] || miss="$miss $s"; done
  [ -z "$miss" ] && break
  G=""; until [ -n "$G" ]; do G=$(pick); [ -z "$G" ] && sleep 300; done
  echo "[$(date)] pass $pass: dreams$miss on GPU $G"
  STEPS="$miss" bash scripts_v5/jobs/job_evalckpt.sh $G 1 rl_t01_lr3.00e-4 none
done
G=""; until [ -n "$G" ]; do G=$(pick); [ -z "$G" ] && sleep 300; done
echo "[$(date)] s09b on GPU $G"; bash scripts_v5/jobs/q_s09b28.sh $G
echo "[$(date)] greedy on GPU $G"; bash scripts_v5/jobs/job_greedy.sh $G
echo "[$(date)] all done"
