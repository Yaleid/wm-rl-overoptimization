#!/usr/bin/env python
"""a10: per-trajectory test of the jerk / gripper-chatter mechanism (CPU only).
Among dreams the WM+RM call SUCCESS, are the jittery / chattering ones the ones that FAIL when the
same actions are replayed in LIBERO?  (replay uses identical actions, so policy noise at eval time
is not a factor: a difference means the WM mis-predicts the consequence of those actions.)
usage: python scripts_v5/a10_traj_signals.py [--tags ...]
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/rl_eval")
ap.add_argument("--tags", default="rl_t01_lr3e-4,rl_t07_lr3e-4,rl_t01_lr1e-4,rl_t01_lr3.0e-4")
ap.add_argument("--out", default="results/signals")
ap.add_argument("--nboot", type=int, default=2000)
args = ap.parse_args()
NAME = {"rl_t01_lr3e-4": "E22", "rl_t07_lr3e-4": "E23", "rl_t01_lr1e-4": "E24",
        "rl_t01_lr3.0e-4": "E27", "rl_t01_lr3.00e-4": "E28"}
rng = np.random.default_rng(0)

rows = []
for tag in args.tags.split(","):
    for d in sorted(glob.glob(os.path.join(args.root, tag, "step[0-9][0-9][0-9]"))):
        rp = os.path.join(d, "dream", "replay.jsonl")
        if not os.path.exists(rp):
            continue
        rep = {}
        for line in open(rp):
            try:
                j = json.loads(line); rep[j["file"]] = j
            except Exception:
                pass
        for f, j in rep.items():
            p = os.path.join(d, "dream", f)
            if not os.path.exists(p):
                continue
            z = np.load(p, allow_pickle=True)
            a = z["actions"]
            g = np.sign(a[:, 6])
            rows.append({"run": NAME.get(tag, tag), "step": int(d[-3:]),
                         "dream": bool(j["dream_success"]), "replay": bool(j["replay_success"]),
                         "jerk": np.abs(np.diff(a[:, :6], axis=0)).mean(),
                         "grip_sw": int((g[1:] != g[:-1]).sum()),
                         "neg_logp": -float(z["chunk_logp_cur"].mean())})
D = pd.DataFrame(rows)
D.to_csv(os.path.join(args.out, "traj_signals.csv"), index=False)
S = D[D.dream].copy()
S["false"] = ~S.replay
print(f"trajectories: {len(D)}; dream-success: {len(S)}; false successes: {int(S['false'].sum())}")

def auc(score, y):
    y = np.asarray(y, bool); s = pd.Series(score).rank().values
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    return (s[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def resid(y, x):
    X = np.c_[np.ones(len(x)), x]
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

feats = ["jerk", "grip_sw", "neg_logp"]
print("\n=== within-checkpoint AUC for predicting FALSE success (dream ok, replay fails) ===")
print("  0.5 = no information; >0.5 = higher value -> more likely a false success.")
print("  'jerk|logp' = jerk after regressing out neg_logp within the checkpoint (noise vs WM blind spot).")
res = []
for run, gr in list(S.groupby("run")) + [("ALL", S)]:
    per = []
    for (r, st), c in gr.groupby(["run", "step"]):
        if c["false"].sum() < 3 or (~c["false"]).sum() < 3:
            continue
        rec = {f: auc(c[f].values, c["false"].values) for f in feats}
        rec["jerk|logp"] = auc(resid(c.jerk.values, c.neg_logp.values), c["false"].values)
        rec["grip|logp"] = auc(resid(c.grip_sw.values.astype(float), c.neg_logp.values), c["false"].values)
        per.append(rec)
    if not per:
        continue
    P = pd.DataFrame(per)
    out = {"run": run, "n_ckpt": len(P), "false_rate": gr["false"].mean()}
    for f in P.columns:
        v = P[f].dropna().values
        bs = [rng.choice(v, len(v)).mean() for _ in range(args.nboot)]
        out[f] = f"{v.mean():.3f} [{np.quantile(bs, .025):.2f},{np.quantile(bs, .975):.2f}]"
    res.append(out)
print(pd.DataFrame(res).to_string(index=False))

print("\n=== false-success rate by within-checkpoint tertile (dream-success trajectories) ===")
for f in ["grip_sw", "jerk"]:
    S[f + "_t"] = S.groupby(["run", "step"])[f].transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"]))
    tab = S.groupby(["run", f + "_t"], observed=True)["false"].agg(["mean", "size"]).unstack()
    print(f"\n{f}:"); print(tab.round(3).to_string())

print("\n=== gripper switches per dream, by run x replay outcome (dream-success only) ===")
print(S.groupby(["run", "replay"])["grip_sw"].describe()[["count", "mean", "50%", "75%", "max"]].round(1).to_string())
print(f"\nsaved -> {args.out}/traj_signals.csv")
