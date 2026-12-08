#!/bin/bash
source $PROJ/env.sh; R=$PROJ/results
echo "== D6 (replay_rm lines / 1600)"; for t in 07 02 01 05 00 08 09; do echo -n "task$t: "; cat $R/bon_formal/task$t/replay_rm.jsonl 2>/dev/null | wc -l; done
for w in wan_s101 opensora_s202; do echo "== $w (done / 400)"; for t in 07 02 01 05 00 08 09; do echo -n "task$t: "; ls $R/wm_replay/$w/task$t/*.npz 2>/dev/null | wc -l; done; done
echo "== pairs"; ls $R/pairs/*/*.mp4 2>/dev/null | wc -l
echo "== RL pilot"; ls -d $R/rl_pilot/*/checkpoints/global_step_* 2>/dev/null | tail -3; grep -h "JOB" $PROJ/logs/n_*_$(date +%m%d)*.log $PROJ/logs/n_*.log 2>/dev/null | sort -u | tail -20
echo "== gpus"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; tmux ls
