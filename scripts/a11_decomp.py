#!/usr/bin/env python
"""a11: where does the dream-vs-real gap come from? (CPU only)
Per checkpoint, over all 200 dreams (4 per start state):
  dream - replay = FS - FF
  FS (false success: dream ok, replay of the same actions fails) is split by the RM's verdict on the REAL replay frames:
     FS_rm  : real_rm_max >= 0.5 -> the RM also calls the real frames a success   = reward-model error
     FS_dyn : real_rm_max <  0.5 -> the RM is right on real frames, the WM imagined a success = dynamics/visual error
  FF (false failure: dream fails, replay succeeds)
  obs   = replay - closed  (closed-loop-specific part)
Needs replay_rm.jsonl from s09b. Step 0 (SFT) uses results/bon_formal/taskTT.
usage: python scripts_v5/a11_decomp.py [--tags ...]
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results")
ap.add_argument("--tags", default="rl_t01_lr3e-4,rl_t07_lr3e-4,rl_t01_lr1e-4,rl_t01_lr3.0e-4,rl_t01_lr3.00e-4")
ap.add_argument("--signals", default="results/signals/signals.csv")
ap.add_argument("--out", default="results/signals/decomp.csv")
args = ap.parse_args()
NAME = {"rl_t01_lr3e-4": "E22", "rl_t07_lr3e-4": "E23", "rl_t01_lr1e-4": "E24",
        "rl_t01_lr3.0e-4": "E27", "rl_t01_lr3.00e-4": "E28"}
TASK = lambda tag: int(tag.split("_t")[1][:2])
S = pd.read_csv(args.signals) if os.path.exists(args.signals) else pd.DataFrame(columns=["run", "step", "closed"])

def load(p):
    rows = []
    for l in open(p):
        try:
            r = json.loads(l)
        except Exception:
            continue
        rows.append(r)
    seen = {}
    for r in rows:
        seen[r["file"]] = r
    return list(seen.values())

out = []
for tag in args.tags.split(","):
    run = NAME.get(tag, tag)
    dirs = [(0, f"{args.root}/bon_formal/task{TASK(tag):02d}")] + \
           [(int(d.split("step")[-1][:3]), d + "/dream") for d in sorted(glob.glob(f"{args.root}/rl_eval/{tag}/step[0-9][0-9][0-9]"))]
    for st, d in dirs:
        p = f"{d}/replay_rm.jsonl"
        if st == 0 or not os.path.exists(p):
            if not os.path.exists(p):
                continue
        R = load(p)
        if st == 0:  # SFT dreams in bon_formal may cover several tasks / N; keep this task's start states only
            lo, hi = TASK(tag) * 50, TASK(tag) * 50 + 49
            R = [r for r in R if lo <= int(r.get("index", -1)) <= hi]
        if not R:
            continue
        D = np.array([r["dream_success"] for r in R]); Rp = np.array([r["replay_success"] for r in R])
        rm = np.array([r["real_rm_max"] >= 0.5 for r in R])
        fs = D & ~Rp
        c = S[(S.run == run) & (S.step == st)].closed
        out.append({"run": run, "step": st, "n": len(R), "dream": D.mean(), "replay": Rp.mean(),
                    "closed": float(c.iloc[0]) if len(c) else np.nan,
                    "FS": fs.mean(), "FS_rm": (fs & rm).mean(), "FS_dyn": (fs & ~rm).mean(),
                    "FF": (~D & Rp).mean(), "rm_share_of_FS": (fs & rm).sum() / max(fs.sum(), 1)})
T = pd.DataFrame(out).sort_values(["run", "step"])
T["obs"] = T.replay - T.closed
T.to_csv(args.out, index=False)
pd.set_option("display.width", 220)
print("=== per checkpoint (rates over all dreams; dream - replay = FS - FF) ===")
print(T.round(3).to_string(index=False))
print("\n=== first vs last third of RL checkpoints (step 0 = SFT shown separately) ===")
cols = ["dream", "replay", "closed", "FS_rm", "FS_dyn", "FF", "obs", "rm_share_of_FS"]
for run, g in T.groupby("run"):
    g0, g = g[g.step == 0], g[g.step > 0]
    k = max(3, len(g) // 3)
    a, b = g.head(k)[cols].mean(), g.tail(k)[cols].mean()
    if len(g0):
        print(f"{run} SFT  : " + "  ".join(f"{c}={g0[c].iloc[0]:.2f}" for c in cols))
    print(f"{run} first: " + "  ".join(f"{c}={a[c]:.2f}" for c in cols) + f"   (steps {list(g.head(k).step)})")
    print(f"{run} last : " + "  ".join(f"{c}={b[c]:.2f}" for c in cols) + f"   (steps {list(g.tail(k).step)})")
print(f"\nsaved -> {args.out}")
