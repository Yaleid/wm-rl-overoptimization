"""Step 8: render LIBERO start frames in the format of the official Wan dataset/*.npy.

The official non-KIR files are a single frame each (about 193 KB = one 256x256x3
image). WorldModelEnv repeats that frame to fill the 5 condition frames, so a
one-frame file is all the world model needs.

File names sort as t00_s00, t00_s01, ..., t09_s49, so the dataset index of a file
equals RLinf's reset_state_id = task * 50 + trial. A dream started from index i
and a replay started from reset_state_id i begin in the same scene.

python s08_make_init_frames.py --out $PROJ/results/init_frames --tasks 0-9
python s08_make_init_frames.py --out $PROJ/results/init_frames_closed --no-gripper-open --tasks 0
"""

import argparse
import os

import numpy as np

from common import TRIALS_PER_TASK, libero_image, make_libero_env, settle

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--tasks", default="0-9")
p.add_argument("--settle-steps", type=int, default=15)
p.add_argument("--no-gripper-open", action="store_true")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
lo, hi = (int(x) for x in a.tasks.split("-")) if "-" in a.tasks else (int(a.tasks),) * 2

for task_id in range(lo, hi + 1):
    env, language, init_states = make_libero_env(task_id)
    for trial in range(TRIALS_PER_TASK):
        obs = settle(env, init_states[trial], a.settle_steps, not a.no_gripper_open)
        frame = {
            "image": libero_image(obs),  # uint8 HWC, 256x256
            "instruction": language,
            "delta_action": np.zeros(7, dtype=np.float32),
            "reset_state_id": task_id * TRIALS_PER_TASK + trial,
        }
        np.save(f"{a.out}/t{task_id:02d}_s{trial:02d}.npy", np.array([frame], dtype=object))
    env.close()
    print(f"task {task_id} done: {language}")
