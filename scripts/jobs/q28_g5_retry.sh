#!/bin/bash
cd $PROJ
EV=results/rl_eval/rl_t01_lr3.00e-4
while pgrep -f "q28_g5.sh" >/dev/null; do sleep 300; done
for pass in 1 2 3; do
  miss=""; for s in 50 60 70 80; do [ -f $EV/step0$s/dream.done ] || miss="$miss $s"; done
  [ -z "$miss" ] && { echo "[$(date)] all g5 dreams done"; exit 0; }
  echo "[$(date)] pass $pass: missing$miss"
  STEPS="$miss" bash scripts_v5/jobs/job_evalckpt.sh 5 1 rl_t01_lr3.00e-4 none
done
echo "[$(date)] still missing after 3 passes"
