#!/bin/bash
# usage: bash job_closedonly.sh <gpu> <task> <tag> "<steps>"
source $PROJ/env.sh; cd $PROJ/RLinf && source .venv/bin/activate
export HYDRA_FULL_ERROR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=$1; TASK=$2; TAG=$3; STEPS=$4
RL=$PROJ/results/$TAG; EV=$PROJ/results/rl_eval/$TAG
M=$PROJ/models/Openvla-oft-SFT-libero-object-traj1; E=$PROJ/RLinf/evaluations/libero
sed "s/env,rollout: all/env,rollout: $G/" $E/libero_object_openvlaoft_eval.yaml > $E/libero_object_openvlaoft_eval_ev$G.yaml
for S in $STEPS; do
  d=$EV/step$(printf %03d $S); mkdir -p $d
  [ -f $d/closed.done ] && { echo "[$(date)] step$S closed already done"; continue; }
  ck=$(ls -d $RL/*/checkpoints/global_step_$S 2>/dev/null | head -1)/actor/model_state_dict/full_weights.pt
  [ -f "$ck" ] || { echo "[$(date)] step$S: no checkpoint $ck"; continue; }
  base=(rollout.model.model_path=$M "+env.eval.task_id_filter=[$TASK]" env.eval.max_episode_steps=256
        env.eval.max_steps_per_rollout_epoch=256 env.eval.reset_gripper_open=True env.eval.video_cfg.save_video=False
        env.eval.total_num_envs=10 env.eval.group_size=1 env.eval.rollout_epoch=5
        rollout.model.is_lora=True rollout.model.lora_rank=32 runner.ckpt_path=$ck)
  for r in 1 2 3 4; do
    n=$(cat $d/closed_r$r.log 2>/dev/null | grep -c "\[libero eval\] task_id=")
    [ "$n" -ge 50 ] && continue
    ( unset CUDA_VISIBLE_DEVICES; bash evaluations/run_eval.sh libero libero_object_openvlaoft_eval_ev$G "${base[@]}" ) \
      > $d/closed_r$r.log 2>&1
  done
  cat $d/closed_r[1-4].log | grep -o "task_id=[0-9]*, trial_id=[0-9]*, success=[A-Za-z]*" > $d/closed.log
  n=$(wc -l < $d/closed.log); [ "$n" -ge 200 ] && touch $d/closed.done
  echo "[$(date)] JOB closedonly step$S closed: $n episodes, success $(grep -c success=True $d/closed.log)"
done
