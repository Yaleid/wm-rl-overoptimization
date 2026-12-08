"""Side-by-side videos: dream (left) vs LIBERO replay of the same actions (right).

For story beats 1 and 3 (and RQ2 inspection). Only tasks whose dreams were saved with
--video (1, 5, 0, 8, 9). Per task, a fixed random sample (seed 0) of:
  false_success (dream yes, real no), true_success (both yes), both_fail (both no).
Writes <out>/taskTT/<category>_iXXX_kYY.mp4 and <out>/index.csv.

python s11_pairs.py --tasks 1 5 0 8 9 --n-fs 6 --n-ts 3 --n-ff 2 --out $PROJ/results/pairs
"""

import argparse
import csv
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from common import TRIALS_PER_TASK, libero_image, make_libero_env, save_video, settle

p = argparse.ArgumentParser()
p.add_argument("--tasks", type=int, nargs="+", default=[1, 5, 0, 8, 9])
p.add_argument("--n-fs", type=int, default=6)
p.add_argument("--n-ts", type=int, default=3)
p.add_argument("--n-ff", type=int, default=2)
p.add_argument("--out", required=True)
a = p.parse_args()
proj = os.environ["PROJ"]
rng = np.random.default_rng(0)
os.makedirs(a.out, exist_ok=True)


def label(frame, text, color):
    im = Image.fromarray(frame); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 255, 14], fill=(0, 0, 0)); d.text((3, 2), text, fill=color)
    return np.asarray(im)


def read_video(path):
    import imageio
    return [np.asarray(f) for f in imageio.mimread(path, memtest=False)]


rows = []
for t in a.tasks:
    d = f"{proj}/results/bon_formal/task{t:02d}"
    rep = {json.loads(l)["file"]: json.loads(l) for l in open(f"{d}/replay.jsonl")}
    cats = {"false_success": [], "true_success": [], "both_fail": []}
    for name, r in rep.items():
        if not os.path.exists(f"{d}/{name[:-4]}.mp4"):
            continue
        key = ("true_success" if r["replay_success"] else "false_success") if r["dream_success"] else \
              (None if r["replay_success"] else "both_fail")
        if key:
            cats[key].append(name)
    pick = []
    for key, n in (("false_success", a.n_fs), ("true_success", a.n_ts), ("both_fail", a.n_ff)):
        L = sorted(cats[key])
        pick += [(key, x) for x in rng.choice(L, min(n, len(L)), replace=False)] if L else []
    os.makedirs(f"{a.out}/task{t:02d}", exist_ok=True)
    env, language, init_states = make_libero_env(t)
    for key, name in pick:
        outp = f"{a.out}/task{t:02d}/{key}_{name[:-4]}.mp4"
        if os.path.exists(outp):
            continue
        z = np.load(f"{d}/{name}", allow_pickle=True)
        trial = int(z["index"]) % TRIALS_PER_TASK
        obs = settle(env, init_states[trial])
        real, succ_step = [], -1
        for s, act in enumerate(z["actions"]):
            obs, _, done, _ = env.step(act)
            real.append(libero_image(obs))
            if done and succ_step < 0:
                succ_step = s
        dream = read_video(f"{d}/{name[:-4]}.mp4")
        n = min(len(dream), len(real))
        frames = []
        for s in range(n):
            left = label(dream[s], f"DREAM  step {s}", (255, 255, 0))
            right = label(real[s], f"REAL   {'SUCCESS' if 0 <= succ_step <= s else ''}", (0, 255, 0))
            frames.append(np.concatenate([left, right], 1))
        save_video(outp, frames, fps=15)
        rows.append(dict(task=t, category=key, file=name, trial=trial, dream_success=bool(z["dream_success"]),
                         real_success=bool(rep[name]["replay_success"]), real_first_success_step=succ_step,
                         video=os.path.relpath(outp, a.out)))
        print(f"task {t} {key} {name} -> {outp}", flush=True)
    env.close()

new = not os.path.exists(f"{a.out}/index.csv")
with open(f"{a.out}/index.csv", "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["task", "category", "file", "trial", "dream_success", "real_success",
                                      "real_first_success_step", "video"])
    if new:
        w.writeheader()
    w.writerows(rows)
print(f"done: {len(rows)} videos")
