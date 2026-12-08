#!/bin/bash
# usage: [STEPS="0 20 40"] bash job_evalckpt.sh <gpu> <task> <tag> [rl_tmux_session]
# STEPS (optional): evaluate only these steps (0 = the SFT closed-loop baseline); lets two GPUs split the work.
# Evaluates every checkpoint of results/<tag> on the task's 50 start states, as checkpoints appear:
#   dream:  4 Wan dreams per state (200), with KL to the SFT policy  -> rl_eval/<tag>/stepNNN/dream/
#   replay: the dream actions executed open-loop in LIBERO            -> .../dream/replay.jsonl
#   closed: the policy acting in LIBERO, 4 runs x 1 episode per state (200), 256 steps, gripper open -> .../closed.log
# Step 000 (the SFT policy) gets a closed-loop run only; its dreams are results/bon_formal/taskTT.
# Polls every 10 min while the RL tmux session exists, then finishes the remaining checkpoints and exits.
source $PROJ/env.sh; cd $PROJ/RLinf && source .venv/bin/activate
export HYDRA_FULL_ERROR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=$1; TASK=$2; T=$(printf %02d $TASK); TAG=$3; SESS=${4:-nRL}; V=$PROJ/scripts_v5
RL=$PROJ/results/$TAG; EV=$PROJ/results/rl_eval/$TAG; mkdir -p $EV
M=$PROJ/models/Openvla-oft-SFT-libero-object-traj1
E=$PROJ/RLinf/evaluations/libero
sed "s/env,rollout: all/env,rollout: $G/" $E/libero_object_openvlaoft_eval.yaml > $E/libero_object_openvlaoft_eval_ev$G.yaml
IDX="$((TASK*50))-$((TASK*50+49))"

closed() {  # $1 = step dir, $2 = full_weights.pt or empty
  # RLinf's eval logs each (task, trial) once and skips repeats, so 4 episodes per state = 4 separate runs
  # of 50 (one per state). Policy sampling is not seeded in the HF rollout worker, so the runs differ.
  local d=$1 ck=$2; mkdir -p $d; [ -f $d/closed.done ] && return
  local base=(rollout.model.model_path=$M "+env.eval.task_id_filter=[$TASK]" env.eval.max_episode_steps=256
              env.eval.max_steps_per_rollout_epoch=256 env.eval.reset_gripper_open=True env.eval.video_cfg.save_video=False
              env.eval.total_num_envs=10 env.eval.group_size=1 env.eval.rollout_epoch=5)
  [ -n "$ck" ] && base+=(rollout.model.is_lora=True rollout.model.lora_rank=32 runner.ckpt_path=$ck)
  for r in 1 2 3 4; do
    local n=$(cat $d/closed_r$r.log 2>/dev/null | grep -c "\[libero eval\] task_id=")
    [ "$n" -ge 50 ] && continue
    ( unset CUDA_VISIBLE_DEVICES; bash evaluations/run_eval.sh libero libero_object_openvlaoft_eval_ev$G "${base[@]}" ) \
      > $d/closed_r$r.log 2>&1
  done
  cat $d/closed_r[1-4].log | grep -o "task_id=[0-9]*, trial_id=[0-9]*, success=[A-Za-z]*" > $d/closed.log
  local n=$(wc -l < $d/closed.log)
  local s1=$(grep -o "task_id=[0-9]*, trial_id=[0-9]*, success=[A-Za-z]*" $d/closed_r1.log | sort | md5sum)
  local s2=$(grep -o "task_id=[0-9]*, trial_id=[0-9]*, success=[A-Za-z]*" $d/closed_r2.log | sort | md5sum)
  [ "$s1" = "$s2" ] && echo "[$(date)] JOB evalckpt WARNING $(basename $d): runs 1 and 2 identical -- sampling may be seeded"
  [ "$n" -ge 200 ] && touch $d/closed.done
  echo "[$(date)] JOB evalckpt $(basename $d) closed: $n episodes, success $(grep -c success=True $d/closed.log)"
}

dream() {  # $1 = step dir, $2 = checkpoint dir
  local d=$1 ck=$2; [ -f $d/dream.done ] && return
  for try in 1 2; do
    CUDA_VISIBLE_DEVICES=$G python $V/s07_dream.py --init-dir $PROJ/results/init_frames --indices $IDX \
      --samples 4 --ckpt $ck --seed 7 --out $d/dream > $d/dream.log 2>&1 && break
    echo "[$(date)] JOB evalckpt $(basename $d) dream failed (try $try)"; sleep 120
  done
  [ "$(ls $d/dream/*.npz 2>/dev/null | wc -l)" -ge 200 ] || return
  CUDA_VISIBLE_DEVICES=$G python $V/s09_replay.py --dream-dir $d/dream >> $d/dream.log 2>&1
  [ "$(wc -l < $d/dream/replay.jsonl)" -ge 200 ] && touch $d/dream.done
  echo "[$(date)] JOB evalckpt $(basename $d) dream: $(grep -h "^batch" $d/dream.log | tail -1)"
}

[ -z "$STEPS" ] || [[ " $STEPS " == *" 0 "* ]] && closed $EV/step000 ""
while true; do
  live=0; tmux has-session -t $SESS 2>/dev/null && live=1
  for ck in $(ls -d $RL/*/checkpoints/global_step_* 2>/dev/null | awk -F'global_step_' '{print $NF" "$0}' | sort -n | cut -d' ' -f2); do
    S=$(printf %03d ${ck##*global_step_}); d=$EV/step$S
    [ -n "$STEPS" ] && [[ " $STEPS " != *" $((10#$S)) "* ]] && continue
    mkdir -p $d
    [ -f $ck/actor/model_state_dict/full_weights.pt ] || continue
    dream $d $ck; closed $d $ck/actor/model_state_dict/full_weights.pt
  done
  [ $live = 0 ] && break
  sleep 600
done
echo "[$(date)] JOB evalckpt $TAG finished"
