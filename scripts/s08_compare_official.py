"""Step 8 check: do our start frames look like the official ones?

1. Print the keys / shapes / dtypes of an official frame (tells us the exact format).
2. For each official plain frame, find the nearest frame of ours (mean abs pixel
   difference). If our render matches the official preprocessing, many official
   frames should have a near-zero match. Run it once for each gripper variant.

python s08_compare_official.py --official $PROJ/models/RLinf-Wan-LIBERO-Object/dataset \
    --ours $PROJ/results/init_frames --out $PROJ/results/s08_compare
"""

import argparse
import glob
import os

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--official", required=True)
p.add_argument("--ours", required=True)
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=60)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

off_files = sorted(f for f in glob.glob(f"{a.official}/*.npy") if "_kir" not in f)
kir_files = sorted(f for f in glob.glob(f"{a.official}/*.npy") if "_kir" in f)
print(f"official plain files: {len(off_files)}, kir files: {len(kir_files)}")

sample = np.load(off_files[0], allow_pickle=True)
print("frames in one plain file:", len(sample))
for k, v in sample[0].items():
    print(f"  {k}: {getattr(v, 'shape', None)} {getattr(v, 'dtype', type(v).__name__)} "
          f"{v if not hasattr(v, 'shape') or v.size < 20 else ''}")
if kir_files:
    print("frames in one kir file:", len(np.load(kir_files[0], allow_pickle=True)))

ours = sorted(glob.glob(f"{a.ours}/*.npy"))
our_imgs = np.stack([np.load(f, allow_pickle=True)[0]["image"] for f in ours]).astype(np.int16)

rows = []
for f in off_files[: a.n]:
    img = np.load(f, allow_pickle=True)[0]["image"].astype(np.int16)
    d = np.abs(our_imgs - img[None]).mean(axis=(1, 2, 3))
    j = int(d.argmin())
    rows.append((os.path.basename(f), os.path.basename(ours[j]), float(d[j])))
for r in rows[:10]:
    print("  %-28s -> %-14s  mean|diff| = %.2f" % r)
dists = np.array([r[2] for r in rows])
print(f"nearest-match distance: median {np.median(dists):.2f}, "
      f"share < 2.0: {(dists < 2.0).mean():.0%}")

side = np.concatenate([np.load(off_files[0], allow_pickle=True)[0]["image"],
                       np.load(f"{a.ours}/{rows[0][1]}", allow_pickle=True)[0]["image"]], axis=1)
Image.fromarray(side.astype(np.uint8)).save(f"{a.out}/official_vs_ours.png")
