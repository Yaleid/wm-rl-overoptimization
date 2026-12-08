"""Step 9: replay imagined action sequences in LIBERO from the same initial state.

Reads every i*_k*.npz written by s07_dream.py, maps dataset index -> reset_state_id
(our init frames are named so that they are equal), executes the saved actions
open-loop, and records whether the BDDL goal was reached at any step.

python s09_replay.py --dream-dir $PROJ/results/bon_small --repeat 2 --video-first 4
--repeat 2 runs each sequence twice; the summary reports how often the two runs
disagree (expected 0 if MuJoCo is deterministic on this machine).
"""

import argparse
import glob
import json
import os

import numpy as np

from common import TRIALS_PER_TASK, libero_image, make_libero_env, save_video, settle

p = argparse.ArgumentParser()
p.add_argument("--dream-dir", required=True)
p.add_argument("--repeat", type=int, default=1)
p.add_argument("--video-first", type=int, default=0, help="save videos for first N files")
p.add_argument("--no-gripper-open", action="store_true", help="must match s08 setting")
a = p.parse_args()

files = sorted(glob.glob(f"{a.dream_dir}/i*_k*.npz"))
out_path = f"{a.dream_dir}/replay.jsonl"
done = set()
if os.path.exists(out_path):
    done = {json.loads(line)["file"] for line in open(out_path)}

envs = {}
disagree = 0
with open(out_path, "a") as out:
    for n, f in enumerate(files):
        name = os.path.basename(f)
        if name in done:
            continue
        d = np.load(f, allow_pickle=True)
        rid = int(d["index"])
        task_id, trial = divmod(rid, TRIALS_PER_TASK)
        if task_id not in envs:
            envs[task_id] = make_libero_env(task_id)
        env, language, init_states = envs[task_id]
        results = []
        for rep in range(a.repeat):
            obs = settle(env, init_states[trial], gripper_open=not a.no_gripper_open)
            frames, success, first = [libero_image(obs)], False, -1
            for t, act in enumerate(d["actions"]):
                obs, _, done_flag, _ = env.step(act)
                if rep == 0 and n < a.video_first:
                    frames.append(libero_image(obs))
                if done_flag and not success:
                    success, first = True, t
            results.append(success)
            if rep == 0 and n < a.video_first:
                save_video(f"{a.dream_dir}/{name[:-4]}_replay.mp4", frames)
        disagree += len(set(results)) > 1
        rec = dict(file=name, index=rid, task=language, replay_success=results[0],
                   first_success_step=first, repeats=results,
                   dream_success=bool(d["dream_success"]))
        out.write(json.dumps(rec) + "\n")
        out.flush()

recs = [json.loads(line) for line in open(out_path)]
dream = np.mean([r["dream_success"] for r in recs])
real = np.mean([r["replay_success"] for r in recs])
both = np.mean([r["dream_success"] and r["replay_success"] for r in recs])
print(f"{len(recs)} sequences | dream {dream:.2f} | replay {real:.2f} | both {both:.2f} "
      f"| gap {dream - real:+.2f} | repeat disagreements this run: {disagree}")
