#!/usr/bin/env python
"""a13: proxy saturation as a stop/deploy rule + checkpoint selection with honest (split-half) scoring. CPU only.
Training logs give, every RL step (32 dreams = 4 groups x 8):
   success_once        dream success of the training rollouts
   loss_mask_fraction  share of samples that still carry a learning signal (non-uniform groups)  [as logged by RLinf]
Rules (deploy = the last saved checkpoint at or before the trigger step):
   SAT-succ(theta): trailing-10-step mean of success_once >= theta
   SAT-mask(phi)  : trailing-10-step mean of loss_mask_fraction <= phi
   SAT-dream(0.93): first checkpoint whose separate dream eval (200 dreams) has success >= 0.93   [12/5 post-hoc]
Thresholds are chosen on the runs given by --explore; runs in --held are scored with them unchanged.
Selection part: every checkpoint's 200 closed-loop episodes are split in halves A/B at random each simulation;
   choose with k episodes from A, score the chosen checkpoint on B (removes the in-sample optimism of a09).
usage: python scripts_v5/a13_saturation.py [--explore E22,E23,E24,E27,E28] [--held E29,E30]
"""
import argparse, glob, os, re
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--logs", default="logs")
ap.add_argument("--signals", default="results/signals/signals.csv")
ap.add_argument("--epsdir", default="results/signals")
ap.add_argument("--explore", default="E22,E23,E24,E27,E28")
ap.add_argument("--held", default="")
ap.add_argument("--nsim", type=int, default=2000)
args = ap.parse_args()
NAME = {"rl_t01_lr3e-4": "E22", "rl_t07_lr3e-4": "E23", "rl_t01_lr1e-4": "E24", "rl_t01_lr3.0e-4": "E27",
        "rl_t01_lr3.00e-4": "E28", "rl_t01_lr1.0e-4": "E29", "rl_t01_lr3.000e-4": "E30", "rl_t01_lr3.0000e-4": "E31"}
TAG = {v: k for k, v in NAME.items()}
EXP = [r for r in args.explore.split(",") if r]; HELD = [r for r in args.held.split(",") if r]
rng = np.random.default_rng(0)

# ---------- training-log curves ----------
GS = re.compile(r"Global Step:\s*(\d+)\s*/")
KV = re.compile(r"([A-Za-z_][\w/]*)=(-?[\d.]+(?:e[-+]?\d+)?)")
WANT = {"success_once": "succ", "loss_mask_fraction": "mask", "rewards": "rew", "advantages_mean": "adv"}
curves = {}
for f in sorted(glob.glob(f"{args.logs}/n_rl*.log") + glob.glob(f"{args.logs}/n_e[23][0-9]_*.log")):
    txt = open(f, errors="ignore").read()
    m = re.search(r"rl_t0\d_lr[0-9.]+e-\d", txt)
    if not m or m.group(0) not in NAME:
        continue
    run, cur, pts = NAME[m.group(0)], None, {}
    for line in txt.splitlines():
        g = GS.search(line)
        if g:
            cur = int(g.group(1))
        if cur is None:
            continue
        for k, v in KV.findall(line):
            short = k.split("/")[-1]
            if short in WANT:
                pts.setdefault(cur, {})[WANT[short]] = float(v)
    if pts:
        curves.setdefault(run, {}).update(pts)
L = {r: pd.DataFrame.from_dict(p, orient="index").sort_index() for r, p in curves.items()}
for r, df in L.items():
    print(f"[log] {r}: steps {df.index.min()}-{df.index.max()}  cols {list(df.columns)}")

S = pd.read_csv(args.signals)
CL = {r: g.sort_values("step") for r, g in S[S.step > 0].groupby("run")}
runs = [r for r in EXP + HELD if r in CL and r in L]
print("\n=== training-log saturation curves at checkpoints (trailing-10-step means) ===")
for r in runs:
    df = L[r].rolling(10, min_periods=5).mean(); g = CL[r]
    line = []
    for s, c in zip(g.step, g.closed):
        row = df.loc[:s].iloc[-1] if len(df.loc[:s]) else None
        sc = f"{row['succ']:.2f}" if row is not None and "succ" in row and not np.isnan(row["succ"]) else "nan"
        mk = f"{row['mask']:.2f}" if row is not None and "mask" in row and not np.isnan(row["mask"]) else "nan"
        line.append(f"{s}:succ {sc} mask {mk} real {c:.2f}")
    print(f"{r}: " + " | ".join(line))

def deploy_step(r, trig):
    g = CL[r]; steps = g.step.values
    if trig is None:
        return steps[-1]
    ok = steps[steps <= trig]
    return ok[-1] if len(ok) else steps[0]

def trigger(r, col, thr, up):
    if col not in L[r]:
        return "na"
    x = L[r][col].rolling(10, min_periods=5).mean()
    hit = x[(x >= thr) if up else (x <= thr)]
    return int(hit.index[0]) if len(hit) else None

def gain(r, stp):
    g = CL[r]; return float(g[g.step == stp].closed.iloc[0] - g.closed.values[-1])

print("\n=== stop-and-deploy at proxy saturation (gain = deployed - last; thresholds chosen on explore runs only) ===")
rules = {}
for col, up, grid in [("succ", True, np.round(np.arange(0.70, 0.99, 0.01), 2)),
                      ("mask", False, np.round(np.arange(0.02, 0.50, 0.01), 2))]:
    best = None
    for thr in grid:
        gs = [gain(r, deploy_step(r, trigger(r, col, thr, up))) for r in EXP if r in L and trigger(r, col, thr, up) != "na"]
        if not gs:
            continue
        key = (min(gs) >= -0.02, np.mean(gs))
        if best is None or key > best[0]:
            best = (key, thr)
    if best is None:
        print(f"  {col}: not in logs"); continue
    thr = best[1]; rules[col] = thr
    print(f"  SAT-{col} thr={thr}:")
    for r in runs:
        t = trigger(r, col, thr, up); d = deploy_step(r, t)
        tag = "held" if r in HELD else "explore"
        print(f"     {r} ({tag}): trigger step {t}, deploy step {d}, closed {CL[r][CL[r].step == d].closed.iloc[0]:.3f}, gain {gain(r, d):+.3f}")
    # robustness: neighbouring thresholds
    nb = [round(thr + dd, 2) for dd in (-0.03, -0.02, -0.01, 0.01, 0.02, 0.03)]
    print("     robustness (mean gain on explore at thr +-0.03): " +
          ", ".join(f"{t}:{np.mean([gain(r, deploy_step(r, trigger(r, col, t, up))) for r in EXP if r in L]):+.3f}" for t in nb))
print("  SAT-dream(0.93, post-hoc): " + ", ".join(
    f"{r}: {gain(r, (CL[r][CL[r].dream_sr >= .93].step.values[:1] if (CL[r].dream_sr >= .93).any() else CL[r].step.values[-1:])[0]):+.3f}"
    for r in runs if "dream_sr" in CL[r]))

# ---------- selection with split halves ----------
print("\n=== checkpoint selection, split-half scoring (choose on half A with k episodes/ckpt, score on half B) ===")
print("    'all'  : choose among all checkpoints        cost = k x n_ckpt real episodes")
print("    'sat+-1': choose among the SAT-succ deploy checkpoint and its two neighbours   cost = 3k")
for r in runs:
    g = CL[r]; steps = g.step.values
    E = [np.load(f) if os.path.exists(f := f"{args.epsdir}/eps_{TAG[r]}_{s:03d}.npy") else None for s in steps]
    if any(e is None or len(e) < 20 for e in E):
        print(f"  {r}: missing episode files"); continue
    dep = deploy_step(r, trigger(r, "succ", rules.get("succ", 2), True)) if "succ" in rules else steps[-1]
    i0 = int(np.where(steps == dep)[0][0]); cand = [i for i in (i0 - 1, i0, i0 + 1) if 0 <= i < len(steps)]
    for k in (10, 20, 50):
        res = {"all": [], "sat+-1": [], "last": [], "oracleB": []}
        for _ in range(args.nsim):
            A, B = [], []
            for e in E:
                p = rng.permutation(len(e)); h = len(e) // 2; A.append(e[p[:h]]); B.append(e[p[h:]])
            ph = np.array([rng.choice(a, min(k, len(a)), replace=False).mean() for a in A])
            sB = np.array([b.mean() for b in B])
            res["all"].append(sB[int(np.argmax(ph))]); res["sat+-1"].append(sB[cand[int(np.argmax(ph[cand]))]])
            res["last"].append(sB[-1]); res["oracleB"].append(sB.max())
        m = {kk: np.mean(v) for kk, v in res.items()}
        print(f"  {r} k={k:2d}: all {m['all']:.3f} (cost {k*len(steps)})  sat+-1 {m['sat+-1']:.3f} (cost {3*k})"
              f"  | last {m['last']:.3f}  oracle-on-B {m['oracleB']:.3f}")
