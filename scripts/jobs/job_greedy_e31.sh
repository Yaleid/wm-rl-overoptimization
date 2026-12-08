#!/bin/bash
# usage: bash job_greedy.sh <gpu>
source $PROJ/env.sh; cd $PROJ/RLinf && source .venv/bin/activate
export HYDRA_FULL_ERROR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=$1; E=$PROJ/RLinf/evaluations/libero; M=$PROJ/models/Openvla-oft-SFT-libero-object-traj1
CFG=libero_object_openvlaoft_eval_greedy$G
sed -e "s/env,rollout: all/env,rollout: $G/" -e "s/do_sample: True/do_sample: False/" \
    $E/libero_object_openvlaoft_eval.yaml > $E/$CFG.yaml
echo "config check:"; grep -n "do_sample\|env,rollout" $E/$CFG.yaml
RL=$PROJ/results/rl_t01_lr3.0000e-4/wan_libero_object_grpo_openvlaoft/checkpoints
for S in 10 80; do
  d=$PROJ/results/rl_eval/rl_t01_lr3.0000e-4/step$(printf %03d $S); mkdir -p $d
  args=(rollout.model.model_path=$M "+env.eval.task_id_filter=[1]" env.eval.max_episode_steps=256
        env.eval.max_steps_per_rollout_epoch=256 env.eval.reset_gripper_open=True env.eval.video_cfg.save_video=False
        env.eval.total_num_envs=10 env.eval.group_size=1 env.eval.rollout_epoch=5)
  [ $S -gt 0 ] && args+=(rollout.model.is_lora=True rollout.model.lora_rank=32
        runner.ckpt_path=$RL/global_step_$S/actor/model_state_dict/full_weights.pt)
  ( unset CUDA_VISIBLE_DEVICES; bash evaluations/run_eval.sh libero $CFG "${args[@]}" ) > $d/closed_greedy.log 2>&1
  echo "[$(date)] E31 greedy step$S: $(grep -c 'success=True' $d/closed_greedy.log) / $(grep -c '\[libero eval\] task_id=' $d/closed_greedy.log)"
done
