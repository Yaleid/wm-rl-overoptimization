#!/bin/bash
# usage: bash job_rlpilot.sh <gpu>
# RL pilot on the lab server (same config as the passed smoke test, longer). Object start frames, no KIR,
# LoRA r32 lr 1e-4, 8 envs x 4 rollout epochs = 4 GRPO groups (32 trajectories) per step, checkpoint every 5 steps.
# Restarts resume from the newest checkpoint.
source $PROJ/env.sh; cd $PROJ/RLinf && source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES; export HYDRA_FULL_ERROR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=$PROJ/RLinf/examples/embodiment/config
sed "s/actor,env,rollout: all/actor,env,rollout: $1/" $C/wan_libero_object_grpo_openvlaoft.yaml > $C/wan_object_pilot$1.yaml
M=$PROJ/models/Openvla-oft-SFT-libero-object-traj1; W=$PROJ/models/RLinf-Wan-LIBERO-Object
OUT=$PROJ/results/rl_pilot
for try in 1 2 3 4 5 6; do
  CK=$(ls -d $OUT/*/checkpoints/global_step_* 2>/dev/null | awk -F'global_step_' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
  R=""; [ -n "$CK" ] && R="runner.resume_dir=$CK"
  echo "[$(date)] JOB rlpilot try $try resume='$CK'"
  python examples/embodiment/train_embodied_agent.py --config-path $C --config-name wan_object_pilot$1 \
    env.train.wan_wm_hf_ckpt_path=$W env.train.initial_image_path=$PROJ/results/init_frames \
    env.train.enable_kir=False actor.model.model_path=$M rollout.model.model_path=$M \
    actor.model.is_lora=True actor.model.lora_rank=32 actor.optim.lr=1e-4 \
    env.train.total_num_envs=8 env.train.rollout_epoch=4 actor.global_batch_size=512 actor.micro_batch_size=8 \
    env.eval.total_num_envs=2 runner.val_check_interval=-1 runner.save_interval=5 runner.max_steps=300 \
    runner.logger.log_path=$OUT $R && break
  echo "[$(date)] JOB rlpilot failed (try $try), retry in 5 min"; sleep 300
done
echo "[$(date)] JOB rlpilot finished"; du -sh $OUT/*/checkpoints/* 2>/dev/null
