"""D6: replay dream actions in LIBERO AND score every real frame with the reward model.

Same replay as s09_replay.py (same settle, same success test), plus: each real frame
after each action goes through the Wan reward model, un-rounded. This gives
  - the reward model's base error rate on real frames (reference for RQ2 attribution),
  - per-step real success (first_success_step) next to the RM's view of the same frames.
Writes <dream-dir>/replay_rm.jsonl (one line per sequence; also re-checks replay_success
against replay.jsonl if present) and <dream-dir>/replay_rm/<name>.npz with rm_prob_real.

python s09b_replay_rm.py --dream-dir $PROJ/results/bon_formal/task07 [--limit 20]
"""

import argparse
import glob
import json
import os

import numpy as np
import torch

from common import TRIALS_PER_TASK, frames_to_rm_input, libero_image, make_libero_env, settle

p = argparse.ArgumentParser()
p.add_argument("--dream-dir", required=True)
p.add_argument("--rm-ckpt", default=None, help="default: Wan-Object resnet_rm.pth")
p.add_argument("--limit", type=int, default=0, help="only the first N files (smoke test)")
p.add_argument("--no-gripper-open", action="store_true", help="must match s08 setting")
a = p.parse_args()

from diffsynth.models.reward_model import ResnetRewModel  # noqa: E402

proj = os.environ["PROJ"]
rm_ckpt = a.rm_ckpt or f"{proj}/models/RLinf-Wan-LIBERO-Object/resnet_rm.pth"
dev = "cuda" if torch.cuda.is_available() else "cpu"
rm = ResnetRewModel(rm_ckpt).eval().to(dev)

files = sorted(glob.glob(f"{a.dream_dir}/i*_k*.npz"))
if a.limit:
    files = files[: a.limit]
os.makedirs(f"{a.dream_dir}/replay_rm", exist_ok=True)
out_path = f"{a.dream_dir}/replay_rm.jsonl"
done = {json.loads(l)["file"] for l in open(out_path)} if os.path.exists(out_path) else set()
old = {}
if os.path.exists(f"{a.dream_dir}/replay.jsonl"):
    old = {json.loads(l)["file"]: json.loads(l)["replay_success"] for l in open(f"{a.dream_dir}/replay.jsonl")}


@torch.no_grad()
def rm_prob(frames):
    x = frames_to_rm_input(frames)
    out = [rm.net(x[s : s + 64].to(dev).clamp(-1, 1)).float().reshape(-1).cpu() for s in range(0, len(x), 64)]
    return torch.cat(out).numpy()


envs, mismatch = {}, 0
with open(out_path, "a") as out:
    for f in files:
        name = os.path.basename(f)
        if name in done:
            continue
        d = np.load(f, allow_pickle=True)
        rid = int(d["index"])
        task_id, trial = divmod(rid, TRIALS_PER_TASK)
        if task_id not in envs:
            envs[task_id] = make_libero_env(task_id)
        env, language, init_states = envs[task_id]
        obs = settle(env, init_states[trial], gripper_open=not a.no_gripper_open)
        frames, success, first = [], False, -1
        for t, act in enumerate(d["actions"]):
            obs, _, done_flag, _ = env.step(act)
            frames.append(libero_image(obs))
            if done_flag and not success:
                success, first = True, t
        pr = rm_prob(frames)
        np.savez_compressed(f"{a.dream_dir}/replay_rm/{name}", rm_prob_real=pr.astype(np.float16))
        ge = np.flatnonzero(pr >= 0.5)
        rec = dict(file=name, index=rid, replay_success=success, first_success_step=first,
                   real_rm_max=float(pr.max()), real_rm_first_ge05=int(ge[0]) if len(ge) else -1,
                   dream_success=bool(d["dream_success"]))
        if name in old and old[name] != success:
            mismatch += 1
            rec["mismatch_vs_replay_jsonl"] = True
        out.write(json.dumps(rec) + "\n")
        out.flush()

recs = [json.loads(l) for l in open(out_path)]
real = np.array([r["replay_success"] for r in recs])
rmok = np.array([r["real_rm_max"] >= 0.5 for r in recs])
print(f"{len(recs)} sequences | replay success {real.mean():.2f} | "
      f"RM>=0.5 somewhere on real frames: given real success {rmok[real].mean() if real.any() else float('nan'):.2f}, "
      f"given real failure {rmok[~real].mean() if (~real).any() else float('nan'):.2f} | "
      f"mismatches vs replay.jsonl this run: {mismatch}")
