#!/bin/bash
# usage: bash night.sh <rl_gpu> <wan_gpu> <opensora_gpu> <render_gpu>   ("-" skips that job)
J=$PROJ/scripts_v4/jobs; L=$PROJ/logs; D=$(date +%m%d)
[ "$1" != - ] && tmux new -d -s nRL "bash $J/job_rlpilot.sh $1 2>&1 | tee $L/n_rlpilot_$D.log; exec bash"
[ "$2" != - ] && tmux new -d -s nWan "bash $J/job_d7.sh $2 wan 101 7 2 1 5 0 8 9 2>&1 | tee $L/n_d7wan_$D.log; exec bash"
[ "$3" != - ] && tmux new -d -s nOS "bash $J/job_d7.sh $3 opensora 202 7 2 1 5 0 8 9 2>&1 | tee $L/n_d8os_$D.log; exec bash"
if [ "$4" != - ]; then
  tmux new -d -s nD6 "(bash $J/job_d6.sh $4 7 2 & bash $J/job_d6.sh $4 1 5 & bash $J/job_d6.sh $4 0 8 & bash $J/job_d6.sh $4 9; wait) 2>&1 | tee $L/n_d6_$D.log; exec bash"
  tmux new -d -s nPair "bash $J/job_pairs.sh $4 2>&1 | tee $L/n_pairs_$D.log; exec bash"
fi
tmux ls
