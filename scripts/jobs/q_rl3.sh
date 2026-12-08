#!/bin/bash
# usage: bash q_rl2.sh <lr> <max_steps>   (task 1). Waits for an EMPTY GPU, trains, then closed-loop evals every 10 steps.
cd $PROJ
LR=$1; MAXS=$2; TAG=rl_t01_lr$LR; LOCK=logs/rl_gpu_claims.txt; touch $LOCK
pick(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
        awk -F', ' '$2<1500 {print $1}' | while read g; do grep -qx "$g" $LOCK || { echo $g; break; }; done; }
G=""; until [ -n "$G" ]; do G=$(pick); [ -z "$G" ] && sleep 300; done
echo $G >> $LOCK
echo "[$(date)] $TAG on GPU $G"
bash scripts_v5/jobs/job_rl1b.sh $G 1 $LR $MAXS
echo "[$(date)] $TAG training done; closed-loop eval"
bash scripts_v5/jobs/job_closedonly.sh $G 1 $TAG "$(seq -s ' ' 10 10 $MAXS)"
sed -i "/^$G\$/d" $LOCK
echo "[$(date)] $TAG all done"
