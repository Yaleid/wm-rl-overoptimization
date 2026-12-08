"""Step 3: can LIBERO render on this machine?

python s03_render_check.py --task 0 --trial 0 --out $PROJ/results/s03
Pass: two PNGs showing the robot arm and the table, same orientation as the
policy's input; the script prints the task language and 'success: False'.
"""

import argparse
import os

from PIL import Image

from common import libero_image, make_libero_env, settle

p = argparse.ArgumentParser()
p.add_argument("--task", type=int, default=0)
p.add_argument("--trial", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

env, language, init_states = make_libero_env(a.task)
print("task:", language, "| num init states:", len(init_states))
obs = settle(env, init_states[a.trial])
Image.fromarray(libero_image(obs)).save(f"{a.out}/t{a.task}_s{a.trial}_start.png")
for _ in range(20):  # move up a little so we see motion
    obs, r, done, info = env.step([0, 0, 0.5, 0, 0, 0, -1])
Image.fromarray(libero_image(obs)).save(f"{a.out}/t{a.task}_s{a.trial}_after20.png")
print("success:", done)
env.close()
