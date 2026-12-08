#!/bin/bash
# usage: bash job_preflight.sh <gpu> <checkpoint_dir>
# 15-minute check of the new evaluation path on an existing checkpoint (e.g. the pilot's global_step_30):
#  1) s07 --debug with --ckpt: LoRA weights load, dreams run, KL to SFT is computed
#  2) closed loop with the checkpoint, task filter and grouped episodes: 1 epoch, 64 steps
source $PROJ/env.sh; cd $PROJ/RLinf && source .venv/bin/activate
export HYDRA_FULL_ERROR=1; G=$1; CK=$2; V=$PROJ/scripts_v5; O=$PROJ/results/preflight; mkdir -p $O
M=$PROJ/models/Openvla-oft-SFT-libero-object-traj1; E=$PROJ/RLinf/evaluations/libero
echo "== 1) dream with checkpoint (debug: 1 diffusion step, 64 steps)"
CUDA_VISIBLE_DEVICES=$G python $V/s07_dream.py --init-dir $PROJ/results/init_frames --indices 50-51 --samples 4 \
  --ckpt $CK --debug --out $O/dream 2>&1 | grep -vE "MessageFactory|TensorRT|robosuite" | tail -6
python -c "
import glob, numpy as np
fs = sorted(glob.glob('$O/dream_debug/*.npz'))
for f in fs[:8]:
    z = np.load(f); print(f.split('/')[-1], 'kl_traj', round(float(z['kl_traj']), 3), 'logp_cur', z['chunk_logp_cur'][:3].round(1), 'logp_ref', z['chunk_logp_ref'][:3].round(1))
print(len(fs), 'files')"
echo "== 2) closed loop with checkpoint, task 1, groups of 4, 64 steps"
sed "s/env,rollout: all/env,rollout: $G/" $E/libero_object_openvlaoft_eval.yaml > $E/libero_object_openvlaoft_eval_ev$G.yaml
( unset CUDA_VISIBLE_DEVICES; bash evaluations/run_eval.sh libero libero_object_openvlaoft_eval_ev$G \
    rollout.model.model_path=$M rollout.model.is_lora=True rollout.model.lora_rank=32 \
    runner.ckpt_path=$CK/actor/model_state_dict/full_weights.pt "+env.eval.task_id_filter=[1]" \
    env.eval.total_num_envs=8 env.eval.group_size=4 env.eval.rollout_epoch=1 env.eval.max_episode_steps=64 \
    env.eval.max_steps_per_rollout_epoch=64 env.eval.reset_gripper_open=True env.eval.video_cfg.save_video=False ) \
    > $O/closed.log 2>&1
grep "\[libero eval\] task_id=" $O/closed.log | head -8
echo "episodes: $(grep -c "\[libero eval\] task_id=" $O/closed.log) (expect 8: 2 states x 4, all task_id=1)"
grep -E "Traceback|Error" $O/closed.log | grep -v MessageFactory | head -5
