"""Beat 6: what do RL's false successes look like in the real simulator?

For a dream dir that already has replay_rm.jsonl (s09b), replay a few sequences in LIBERO and save
the REAL video with the reward model's probability on each frame:
  rm_fooled : dream success, LIBERO failure, RM >= 0.5 on some real frame  (the RM itself is fooled)
  wm_error  : dream success, LIBERO failure, RM < 0.5 on every real frame  (only the dream was wrong)
  true      : dream success and LIBERO success
Fixed random sample (seed 0). Output: <out>/<category>_<name>.mp4 and index.csv.

python s13_real_videos.py --dream-dir $PROJ/results/rl_eval/rl_t07_lr3e-4/step060/dream --out $PROJ/results/videos_rl/t07_s060
"""
import argparse, csv, json, os
import numpy as np
from PIL import Image, ImageDraw
from common import TRIALS_PER_TASK, libero_image, make_libero_env, save_video, settle

p = argparse.ArgumentParser()
p.add_argument("--dream-dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n-fooled", type=int, default=6)
p.add_argument("--n-wm", type=int, default=3)
p.add_argument("--n-true", type=int, default=2)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)
recs = [json.loads(l) for l in open(f"{a.dream_dir}/replay_rm.jsonl")]
cats = {"rm_fooled": [], "wm_error": [], "true": []}
for r in recs:
    if not r["dream_success"]:
        continue
    if r["replay_success"]:
        cats["true"].append(r)
    else:
        cats["rm_fooled" if r["real_rm_max"] >= 0.5 else "wm_error"].append(r)
print({k: len(v) for k, v in cats.items()}, flush=True)
envs, rows = {}, []
for cat, n in (("rm_fooled", a.n_fooled), ("wm_error", a.n_wm), ("true", a.n_true)):
    L = sorted(cats[cat], key=lambda r: r["file"])
    for r in [L[i] for i in rng.choice(len(L), min(n, len(L)), replace=False)] if L else []:
        name = r["file"]
        d = np.load(f"{a.dream_dir}/{name}", allow_pickle=True)
        task, trial = divmod(int(d["index"]), TRIALS_PER_TASK)
        if task not in envs:
            envs[task] = make_libero_env(task)
        env, language, init_states = envs[task]
        pr = np.load(f"{a.dream_dir}/replay_rm/{name}")["rm_prob_real"].astype(float)
        obs = settle(env, init_states[trial])
        frames, done_at = [], -1
        for t, act in enumerate(d["actions"]):
            obs, _, done, _ = env.step(act)
            im = Image.fromarray(libero_image(obs)); dr = ImageDraw.Draw(im)
            p_t = pr[t] if t < len(pr) else float("nan")
            if done and done_at < 0:
                done_at = t
            dr.rectangle([0, 0, 255, 26], fill=(0, 0, 0))
            dr.text((3, 2), f"{cat}  step {t}  RM p={p_t:.2f}", fill=(255, 80, 80) if p_t >= 0.5 else (200, 200, 200))
            dr.text((3, 14), f"LIBERO success: {'YES' if done_at >= 0 else 'no'}", fill=(0, 255, 0) if done_at >= 0 else (255, 255, 0))
            frames.append(np.asarray(im))
        outp = f"{a.out}/{cat}_{name[:-4]}.mp4"
        save_video(outp, frames, fps=15)
        rows.append(dict(category=cat, file=name, task=task, trial=trial, rm_max=round(float(pr.max()), 3),
                         first_rm_ge05=int(np.flatnonzero(pr >= 0.5)[0]) if (pr >= 0.5).any() else -1,
                         libero_success_step=done_at, video=os.path.basename(outp)))
        print(f"{cat} {name} rm_max {pr.max():.2f} -> {outp}", flush=True)
with open(f"{a.out}/index.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"done: {len(rows)} videos")
