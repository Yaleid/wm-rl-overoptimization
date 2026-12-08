"""D7/D8: feed saved action sequences back into a world model (no policy).

Uses: (1) Wan with new seeds -> how stable the dream outcome is for the same actions
(RQ3 self-consistency signal; dream noise); (2) OpenSora -> independent examiner (RQ3);
(3) regenerate dream videos for runs saved without --video (RQ2 inspection).

Wan (main venv):
  python s10_wm_replay.py --src $PROJ/results/bon_formal/task07 --wm wan --seed 101 \
      --out $PROJ/results/wm_replay/wan_s101/task07 [--limit 16] [--video]
OpenSora (use RLinf/.venv-opensora):
  python s10_wm_replay.py --src ... --wm opensora --out $PROJ/results/wm_replay/opensora/task07

Start frames come from --init-dir (default: our rendered Object frames), indexed by the
`index` stored in each source file, exactly as in s07_dream.py.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from common import load_cfg, save_video, wrap_rm_prob

p = argparse.ArgumentParser()
p.add_argument("--src", required=True, help="dir with i*_k*.npz from s07_dream.py")
p.add_argument("--wm", choices=["wan", "opensora"], default="wan")
p.add_argument("--init-dir", default=None)
p.add_argument("--seed", type=int, default=101)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--only-files", default=None, help="text file with npz names to replay")
p.add_argument("--video", action="store_true")
p.add_argument("--debug", action="store_true", help="1 diffusion step (Wan only); not data")
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
proj = os.environ["PROJ"]
init_dir = a.init_dir or f"{proj}/results/init_frames"

if a.wm == "wan":
    cfg = load_cfg("wan_libero_object_grpo_openvlaoft",
                   [f"env.train.wan_wm_hf_ckpt_path={proj}/models/RLinf-Wan-LIBERO-Object"])
else:
    cfg = load_cfg("opensora_libero_spatial_grpo_openvlaoft",
                   [f"env.train.opensora_wm_hf_ckpt_path={proj}/models/RLinf-OpenSora-LIBERO-Object",
                    "env.train.task_suite_name=libero_object",
                    f"env.train.world_model_cfg.stats_path={proj}/models/opensora_object_stats.json"])

files = sorted(glob.glob(f"{a.src}/i*_k*.npz"))
if a.only_files:
    keep = {l.strip() for l in open(a.only_files) if l.strip()}
    files = [f for f in files if os.path.basename(f) in keep]
if a.limit:
    files = files[: a.limit]
todo = [f for f in files if not os.path.exists(f"{a.out}/{os.path.basename(f)}")]
print(f"{len(files)} source files, {len(todo)} to do", flush=True)

from omegaconf import open_dict  # noqa: E402

from rlinf.envs.sim.world_model import WorldModelEnv  # noqa: E402

first = np.load(todo[0], allow_pickle=True) if todo else None
horizon = len(first["actions"]) if first is not None else 256
env_cfg = cfg.env.train
with open_dict(env_cfg):
    env_cfg.initial_image_path = init_dir
    env_cfg.enable_kir = False
    env_cfg.use_fixed_reset_state_ids = False
    env_cfg.use_rel_reward = False
    env_cfg.auto_reset = False
    env_cfg.ignore_terminations = True
    env_cfg.max_episode_steps = horizon
    env_cfg.max_steps_per_rollout_epoch = horizon
    env_cfg.group_size = 1
    env_cfg.enable_offload = False
    env_cfg.seed = a.seed
    if a.debug and a.wm == "wan":
        env_cfg.num_inference_steps = 1
env = WorldModelEnv(env_cfg, num_envs=a.batch, seed_offset=0, total_num_processes=1)
rm_store = wrap_rm_prob(env.reward_model)
json.dump(dict(vars(a), horizon=horizon, start=time.ctime()), open(f"{a.out}/meta.json", "w"), indent=1)

for b0 in range(0, len(todo), a.batch):
    group = todo[b0 : b0 + a.batch]
    src = [np.load(f, allow_pickle=True) for f in group]
    pad = a.batch - len(src)
    ep = np.array([int(d["index"]) for d in src] + [int(src[-1]["index"])] * pad)
    acts = np.stack([d["actions"] for d in src] + [src[-1]["actions"]] * pad)  # [B, horizon, 7]
    t0 = time.time()
    env.seed = a.seed * 1_000_000 + b0
    env.reset(episode_indices=ep)
    rm_store.clear()
    scores, probs, frames = [], [], []
    for c in range(horizon // env.chunk):
        chunk = torch.as_tensor(acts[:, c * env.chunk : (c + 1) * env.chunk], dtype=torch.float32)
        _, rew, _, _, infos = env.chunk_step(chunk)
        scores.append(rew.float().cpu().numpy())
        probs.append(rm_store.pop().reshape(a.batch, env.chunk).numpy())
        if a.video:
            f = env.current_obs[:, :, 0, -env.chunk:]
            frames.append(((f.permute(0, 2, 3, 4, 1).float().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8))
    success = infos[-1]["episode"]["success_once"].cpu().numpy()
    scores, probs = np.stack(scores, 1), np.stack(probs, 1)
    for r, (f, d) in enumerate(zip(group, src)):
        name = os.path.basename(f)
        np.savez_compressed(f"{a.out}/{name}", index=int(d["index"]), sample=int(d["sample"]),
                            wm=a.wm, wm_seed=env.seed, slot=r, rm_scores=scores[r].reshape(-1),
                            rm_prob=probs[r].reshape(-1), dream_success=bool(success[r]),
                            src_dream_success=bool(d["dream_success"]))
        if a.video:
            save_video(f"{a.out}/{name[:-4]}.mp4", np.concatenate([fr[r] for fr in frames], 0))
    agree = np.mean([bool(success[r]) == bool(d["dream_success"]) for r, d in enumerate(src)])
    print(f"batch {b0 // a.batch}: {len(group)} seqs, {time.time() - t0:.0f}s, success {success[:len(group)].mean():.2f}, "
          f"agree with source dream {agree:.2f}, peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
