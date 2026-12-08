#!/bin/bash
# usage: bash job_rl1.sh <gpu> <task> <lr> [max_steps]
# Single-task GRPO in the Wan dream (beat 5). Only that task's 50 start frames are visible to the env,
# so every GRPO group is the same task. LoRA r32, 8 envs x 4 rollout epochs = 4 groups of 8 per step.
# Checkpoint every 10 steps (about 29GB each). Restarts resume from the newest checkpoint.
# Output: $PROJ/results/rl_tTT_lr<lr>/
source $PROJ/env.sh; cd $PROJ/RLinf && source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES; export HYDRA_FULL_ERROR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=$1; T=$(printf %02d $2); LR=$3; MAXS=${4:-300}; TAG=rl_t${T}_lr$LR
INIT=$PROJ/results/init_frames_t$T; mkdir -p $INIT
ln -sf $PROJ/results/init_frames/t${T}_s*.npy $INIT/
N=$(ls $INIT/*.npy | wc -l); [ "$N" = 50 ] || { echo "[$(date)] JOB rl1 expected 50 start frames in $INIT, found $N"; exit 1; }
C=$PROJ/RLinf/examples/embodiment/config
sed "s/actor,env,rollout: all/actor,env,rollout: $G/" $C/wan_libero_object_grpo_openvlaoft.yaml > $C/wan_object_rl$G.yaml
M=$PROJ/models/Openvla-oft-SFT-libero-object-traj1; W=$PROJ/models/RLinf-Wan-LIBERO-Object
OUT=$PROJ/results/$TAG
for try in 1 2 3 4 5 6; do
  CK=$(ls -d $OUT/*/checkpoints/global_step_* 2>/dev/null | awk -F'global_step_' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
  R=""; [ -n "$CK" ] && R="runner.resume_dir=$CK"
  echo "[$(date)] JOB rl1 $TAG try $try resume='$CK'"
  python examples/embodiment/train_embodied_agent.py --config-path $C --config-name wan_object_rl$G \
    env.train.wan_wm_hf_ckpt_path=$W env.train.initial_image_path=$INIT \
    env.train.enable_kir=False actor.model.model_path=$M rollout.model.model_path=$M \
    actor.model.is_lora=True actor.model.lora_rank=32 actor.optim.lr=$LR \
    env.train.total_num_envs=8 env.train.rollout_epoch=4 actor.global_batch_size=512 actor.micro_batch_size=8 \
    env.eval.total_num_envs=2 runner.val_check_interval=-1 runner.save_interval=10 runner.max_steps=$MAXS \
    runner.logger.log_path=$OUT $R && break
  echo "[$(date)] JOB rl1 failed (try $try), retry in 5 min"; sleep 300
done
echo "[$(date)] JOB rl1 $TAG finished"
