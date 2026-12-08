"""Steps 7 and 11: imagined rollouts (policy + Wan + reward model), outside Ray.

For each dataset index we run `--samples` rollouts from the same start frame.
Saved per rollout: the executed actions (after RLinf's LIBERO gripper processing,
exactly what the world model received), per-frame reward-model scores, the
imagined success flag, the policy's per-chunk log-probabilities, and optionally a video.

Step 7 (official start frames, look at videos):
  python s07_dream.py --init-dir $PROJ/models/RLinf-Wan-LIBERO-Object/dataset \
      --indices 0-3 --samples 1 --video --out $PROJ/results/s07
Step 11 (our start frames, small BoN):
  python s07_dream.py --init-dir $PROJ/results/init_frames --indices 0-9 \
      --samples 8 --out $PROJ/results/bon_small

Measurement settings differ from training on purpose: no KIR (every rollout starts
at a real initial state), raw reward-model scores (use_rel_reward False), fixed
horizon with no early stop (ignore_terminations, no auto reset).
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from common import load_cfg, save_video, wrap_rm_prob

p = argparse.ArgumentParser()
p.add_argument("--init-dir", required=True)
p.add_argument("--indices", default="0-3", help="dataset indices, e.g. 0-49, 3,7,9 or 0-9,50-59")
p.add_argument("--samples", type=int, default=1, help="rollouts per start frame")
p.add_argument("--batch", type=int, default=8, help="rollouts run in parallel")
p.add_argument("--horizon", type=int, default=256, help="env steps; multiple of 8")
p.add_argument("--policy", default=None, help="policy model dir (default: config)")
p.add_argument("--ckpt", default=None,
               help="RL checkpoint: a global_step_N dir or its actor/model_state_dict/full_weights.pt")
p.add_argument("--lora-rank", type=int, default=32, help="LoRA rank used in training (with --ckpt)")
p.add_argument("--wm-dir", default=None, help="RLinf-Wan-LIBERO-Object dir")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--video", action="store_true")
p.add_argument("--debug", action="store_true",
               help="pipeline check only: 1 diffusion step, horizon 64; results are NOT data")
p.add_argument("--out", required=True)
a = p.parse_args()
if a.debug:
    a.horizon = 64
    a.out = a.out.rstrip("/") + "_debug"
os.makedirs(a.out, exist_ok=True)

proj = os.environ["PROJ"]
wm_dir = a.wm_dir or f"{proj}/models/RLinf-Wan-LIBERO-Object"
policy_dir = a.policy or f"{proj}/models/Openvla-oft-SFT-libero-object-traj1"
overrides = [
    f"env.train.wan_wm_hf_ckpt_path={wm_dir}",
    f"actor.model.model_path={policy_dir}",
    f"rollout.model.model_path={policy_dir}",
]
if a.ckpt:  # LoRA-trained checkpoint: build the same LoRA-wrapped model it was saved from
    overrides += ["actor.model.is_lora=True", f"actor.model.lora_rank={a.lora_rank}"]
cfg = load_cfg(overrides=overrides)

indices = []
for part in a.indices.split(","):  # "0-9,50-59" or "3,7,9"
    lo, _, hi = part.partition("-")
    indices += list(range(int(lo), int(hi or lo) + 1))
jobs = [(i, k) for i in indices for k in range(a.samples)]

# ---- world-model env (measurement settings) ----
from omegaconf import open_dict  # noqa: E402

from rlinf.envs.action_utils import prepare_actions  # noqa: E402
from rlinf.envs.sim.world_model import WorldModelEnv  # noqa: E402
from rlinf.models import get_model  # noqa: E402

env_cfg = cfg.env.train
with open_dict(env_cfg):
    env_cfg.initial_image_path = a.init_dir
    env_cfg.enable_kir = False
    env_cfg.use_fixed_reset_state_ids = False
    env_cfg.use_rel_reward = False
    env_cfg.auto_reset = False
    env_cfg.ignore_terminations = True
    env_cfg.max_episode_steps = a.horizon
    env_cfg.group_size = 1
    env_cfg.enable_offload = False
    env_cfg.seed = a.seed
    if a.debug:
        env_cfg.num_inference_steps = 1
env = WorldModelEnv(env_cfg, num_envs=a.batch, seed_offset=0, total_num_processes=1)
rm_store = wrap_rm_prob(env.reward_model)

# ---- policy ----
model_cfg = cfg.actor.model
policy = get_model(model_cfg).eval()
ckpt_file = None
if a.ckpt:
    ckpt_file = a.ckpt
    if os.path.isdir(ckpt_file):
        ckpt_file = os.path.join(ckpt_file, "actor/model_state_dict/full_weights.pt")
    sd = torch.load(ckpt_file, map_location="cpu")
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    n_lora = sum("lora_" in k for k in sd)
    miss_lora = [k for k in missing if "lora_" in k]
    print(f"ckpt {ckpt_file}: {len(sd)} tensors ({n_lora} LoRA), missing {len(missing)} "
          f"(LoRA {len(miss_lora)}), unexpected {len(unexpected)}", flush=True)
    if n_lora == 0 or miss_lora or unexpected:
        raise SystemExit(f"checkpoint does not match the LoRA model: missing LoRA {miss_lora[:3]}, "
                         f"unexpected {list(unexpected)[:3]}")
    del sd


def chunk_logprob(fwd_inputs, reference):
    """Sum over the chunk's action tokens of log pi(a | s) for the sampled tokens.

    reference=True scores them with the LoRA adapter disabled, i.e. under the SFT policy.
    """
    fi = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in fwd_inputs.items()}
    kw = dict(forward_inputs=fi, compute_logprobs=True, temperature=sp.temperature_train, top_k=sp.top_k)
    with torch.no_grad():
        if reference:
            with policy.disable_adapter():
                out = policy.default_forward(**kw)
        else:
            out = policy.default_forward(**kw)
    return out["logprobs"].float().reshape(out["logprobs"].shape[0], -1).sum(-1).cpu().numpy()
sp = cfg.rollout.sampling_params
sample_kwargs = dict(do_sample=True, temperature=sp.temperature_train, top_k=sp.top_k,
                     top_p=sp.top_p, max_new_tokens=None)

meta = dict(vars(a), version="v3: rm_prob saved; LoRA ckpt + KL to SFT", ckpt_file=ckpt_file, temperature=sp.temperature_train,
            num_inference_steps=env_cfg.num_inference_steps, start=time.ctime())
json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1, default=str)
n_chunks = a.horizon // env.chunk

for b0 in range(0, len(jobs), a.batch):
    batch = jobs[b0 : b0 + a.batch]
    todo = [(i, k) for i, k in batch if not os.path.exists(f"{a.out}/i{i:03d}_k{k:02d}.npz")]
    if not todo:
        continue
    ep = np.array([i for i, _ in batch] + [batch[-1][0]] * (a.batch - len(batch)))
    t0 = time.time()
    # Wan draws one noise tensor per batch from this seed: give every batch its own
    # seed, otherwise slot r of every batch reuses the same noise.
    batch_seed = a.seed * 1_000_000 + b0
    env.seed = batch_seed
    obs, _ = env.reset(episode_indices=ep)
    acts, scores, probs, logps, frames = [], [], [], [], []
    lp_cur, lp_ref = [], []
    rm_store.clear()
    for _ in range(n_chunks):
        with torch.no_grad():
            raw, res = policy.predict_action_batch(env_obs=obs, **sample_kwargs)
        exec_a = prepare_actions(raw_chunk_actions=raw, env_type="world_model",
                                 model_type=model_cfg.model_type,
                                 num_action_chunks=model_cfg.num_action_chunks,
                                 action_dim=model_cfg.action_dim, wm_env_type="libero",
                                 env_cfg=env_cfg)
        exec_a = torch.as_tensor(np.asarray(exec_a), dtype=torch.float32)
        obs_list, rew, _, _, infos = env.chunk_step(exec_a)
        obs = obs_list[-1]
        acts.append(exec_a.numpy())
        scores.append(rew.float().cpu().numpy())  # RM output per frame [B, 8], rounded to 0/1
        probs.append(rm_store.pop().reshape(a.batch, env.chunk).numpy())  # un-rounded probability
        logps.append(res["prev_logprobs"].float().sum(-1).cpu().numpy())  # [B]
        if a.ckpt:  # same sampled tokens scored under the trained and the SFT policy
            lp_cur.append(chunk_logprob(res["forward_inputs"], reference=False))
            lp_ref.append(chunk_logprob(res["forward_inputs"], reference=True))
        if a.video:
            f = env.current_obs[:, :, 0, -env.chunk:]  # [B, 3, 8, H, W] in [-1, 1]
            frames.append(((f.permute(0, 2, 3, 4, 1).float().cpu().numpy() + 1) * 127.5)
                          .clip(0, 255).astype(np.uint8))
    success = infos[-1]["episode"]["success_once"].cpu().numpy()
    acts, scores, logps = np.stack(acts, 1), np.stack(scores, 1), np.stack(logps, 1)
    probs = np.stack(probs, 1)
    extra = {}
    if a.ckpt:
        lp_cur, lp_ref = np.stack(lp_cur, 1), np.stack(lp_ref, 1)  # [B, n_chunks]
        extra = lambda r: dict(chunk_logp_cur=lp_cur[r], chunk_logp_ref=lp_ref[r],
                               kl_traj=float((lp_cur[r] - lp_ref[r]).sum()))
    for r, (i, k) in enumerate(batch):
        np.savez_compressed(f"{a.out}/i{i:03d}_k{k:02d}.npz", index=i, sample=k, wm_seed=batch_seed, slot=r,
                            actions=acts[r].reshape(-1, 7),     # [horizon, 7]
                            rm_scores=scores[r].reshape(-1),    # [horizon], 0/1
                            rm_prob=probs[r].reshape(-1),       # [horizon], probability
                            chunk_logprob=logps[r],             # [n_chunks]
                            dream_success=bool(success[r]),
                            task=obs["task_descriptions"][r],
                            **(extra(r) if a.ckpt else {}))
        if a.video:
            save_video(f"{a.out}/i{i:03d}_k{k:02d}.mp4",
                       np.concatenate([fr[r] for fr in frames], 0))
    print(f"batch {b0 // a.batch}: {len(batch)} rollouts, {time.time() - t0:.0f}s, "
          f"dream success {success[: len(batch)].mean():.2f}, "
          + (f"KL to SFT {np.mean([(lp_cur[r] - lp_ref[r]).sum() for r in range(len(batch))]):.2f}, " if a.ckpt else "") +
          f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
