#!/usr/bin/env python
"""a12: second round of ⑦ signals, aimed at the mechanism (CPU only).
New candidates (never computed on E28 before 12/5 pre-registration):
  logp      policy log-prob of its own dream actions (lower = wider policy)            [post-hoc, reference only]
  sat       share of arm-action entries at/over the demo-data bounds (q01/q99)          (B: leaving WM's data)
  zdist     mean |z| of arm actions vs demo-data mean/std                              (B)
  rm_back   share of dream successes whose RM prob falls back below 0.5 after success (E: dream plausibility)
  rm_mid    share of frames with 0.1 < RM prob < 0.9                                    (E)
  replay-k  sparse REPLAY of k dreams per checkpoint (real, but measures WM error)      (F)
Evaluation without the turning-point label ("stop-and-deploy"):
  a rule fires at checkpoint a -> deploy the checkpoint just before a; utility = its true closed loop minus the last one's.
  Rules are chosen on the explore runs (E22 E23 E24 E27) and then applied to E28 unchanged.
usage: python scripts_v5/a12_signals2.py [--stats models/opensora_object_stats.json]
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/rl_eval")
ap.add_argument("--stats", default="models/opensora_object_stats.json")
ap.add_argument("--signals", default="results/signals/signals.csv")
ap.add_argument("--out", default="results/signals")
ap.add_argument("--nsim", type=int, default=2000)
args = ap.parse_args()
TAGS = {"rl_t01_lr3e-4": "E22", "rl_t07_lr3e-4": "E23", "rl_t01_lr1e-4": "E24",
        "rl_t01_lr3.0e-4": "E27", "rl_t01_lr3.00e-4": "E28"}
EXPLORE, HELD = ["E22", "E23", "E24", "E27"], "E28"
rng = np.random.default_rng(0)

st = json.load(open(args.stats))["action"]
q01, q99 = np.array(st["q01"]), np.array(st["q99"])
mu, sd = np.array(st["mean"]), np.array(st["std"]) + 1e-8
mask = np.array(st.get("mask", [True] * 6 + [False]), bool)
arm = np.arange(6)
span = q99 - q01
print("demo action stats: arm dims", list(arm), "q01", np.round(q01, 3), "q99", np.round(q99, 3))

# ---------------- per-trajectory features ----------------
rows = []
for tag, run in TAGS.items():
    for d in sorted(glob.glob(f"{args.root}/{tag}/step[0-9][0-9][0-9]")):
        stp = int(d[-3:])
        rp = f"{d}/dream/replay.jsonl"
        rep = {}
        if os.path.exists(rp):
            for l in open(rp):
                try:
                    j = json.loads(l); rep[j["file"]] = j
                except Exception:
                    pass
        for f in glob.glob(f"{d}/dream/i*_k*.npz"):
            z = np.load(f, allow_pickle=True)
            a = z["actions"][:, arm]; p = z["rm_prob"].astype(float)
            ds = bool(z["dream_success"])
            first = int(np.argmax(p >= .5)) if (p >= .5).any() else -1
            j = rep.get(os.path.basename(f))
            rows.append({"run": run, "step": stp, "dream": ds,
                         "replay": (bool(j["replay_success"]) if j else np.nan),
                         "logp": float(z["chunk_logp_cur"].mean()),
                         "sat": float(((a <= q01[arm] + .01 * span[arm]) | (a >= q99[arm] - .01 * span[arm])).mean()),
                         "zdist": float(np.abs((a - mu[arm]) / sd[arm]).mean()),
                         "rm_back": float(first >= 0 and (p[first:] < .5).any()),
                         "rm_mid": float(((p > .1) & (p < .9)).mean())})
D = pd.DataFrame(rows)
D.to_csv(f"{args.out}/traj_signals2.csv", index=False)
print(f"trajectories: {len(D)}  (with replay: {D.replay.notna().sum()})")
print(f"RM prob strictly between 0.1 and 0.9: {D.rm_mid.mean():.4f} of frames overall"
      f"  -> {'RM is ~binary; E-type RM-shape signals carry little information' if D.rm_mid.mean() < .01 else 'usable'}")

# ---------------- trajectory level: AUC for false success ----------------
def auc(s, y):
    y = np.asarray(y, bool); r = pd.Series(s).rank().values; n1, n0 = y.sum(), (~y).sum()
    return np.nan if n1 == 0 or n0 == 0 else (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
S = D[D.dream & D.replay.notna()].copy(); S["false"] = ~S.replay.astype(bool); S["neg_logp"] = -S.logp
feats = ["neg_logp", "sat", "zdist", "rm_back"]
print("\n=== within-checkpoint AUC, false success (0.5 = none) ===")
res = []
for run, g in list(S.groupby("run")) + [("ALL", S)]:
    per = [{f: auc(c[f].values, c["false"].values) for f in feats}
           for _, c in g.groupby(["run", "step"]) if c["false"].sum() >= 3 and (~c["false"]).sum() >= 3]
    P = pd.DataFrame(per); res.append({"run": run, "n_ckpt": len(P), **{f: round(P[f].mean(), 3) for f in feats}})
print(pd.DataFrame(res).to_string(index=False))

# ---------------- checkpoint level ----------------
C = D.groupby(["run", "step"]).agg(logp=("logp", "mean"), sat=("sat", "mean"), zdist=("zdist", "mean"),
                                    rm_back=("rm_back", lambda x: x[D.loc[x.index, "dream"]].mean()),
                                    replay=("replay", "mean")).reset_index()
sig = pd.read_csv(args.signals)[["run", "step", "closed", "d"]]
C = C.merge(sig, on=["run", "step"], how="left").sort_values(["run", "step"])
C = C[C.step > 0]
med3 = lambda x: pd.Series(x).rolling(3, min_periods=3).median().values
C["closed3"] = C.groupby("run")["closed"].transform(lambda x: med3(x.values))
pd.set_option("display.width", 200)
print("\n=== checkpoint table ===")
print(C.round(3).to_string(index=False))

# direction: +1 means "higher = worse"
DIR = {"neg_logp": +1, "sat": +1, "zdist": +1, "rm_back": +1}
C["neg_logp"] = -C["logp"]
print("\n=== per-run Spearman(signal, closed3) (expected negative) ===")
out = []
for s in DIR:
    r = {"signal": s}
    for run, g in C.groupby("run"):
        g = g.dropna(subset=["closed3", s])
        r[run] = round(g[s].rank().corr(g.closed3.rank()), 2) if len(g) >= 4 else np.nan
    out.append(r)
print(pd.DataFrame(out).to_string(index=False))

# ---------------- stop-and-deploy rules ----------------
def fire(vals, thr):
    """alarm at first i>=1 where value >= running min (of earlier ckpts) + thr; returns index or None"""
    lo = vals[0]
    for i in range(1, len(vals)):
        if vals[i] >= lo + thr:
            return i
        lo = min(lo, vals[i])
    return None

def utility(cl, a):
    dep = len(cl) - 1 if a is None else max(a - 1, 0)
    return cl[dep] - cl[-1], dep

print("\n=== stop-and-deploy: rule = signal rises >= thr above its running minimum; deploy the ckpt before the alarm ===")
print("    gain = true closed of deployed ckpt - last ckpt (0 = no alarm). thr chosen to maximise mean gain on E22,E23,E24,E27 with no gain < -0.05.")
summary = []
for s in DIR:
    vals_all = C.dropna(subset=[s])
    spread = np.nanpercentile(vals_all[s], 90) - np.nanpercentile(vals_all[s], 10)
    grid = np.linspace(0.05, 1.5, 30) * spread
    best = None
    for thr in grid:
        gains = []
        for run in EXPLORE:
            g = C[C.run == run].dropna(subset=[s])
            if len(g) < 3:
                continue
            gains.append(utility(g.closed.values, fire(g[s].values, thr))[0])
        if gains and min(gains) >= -0.05 and (best is None or np.mean(gains) > best[1] + 1e-9):
            best = (thr, np.mean(gains))
    if best is None:
        print(f"  {s:9s}: no threshold without a loss > 0.05 on the explore runs"); continue
    thr = best[0]; line = []
    for run in EXPLORE + [HELD]:
        g = C[C.run == run].dropna(subset=[s])
        if len(g) < 3:
            line.append(f"{run}: n/a"); continue
        a = fire(g[s].values, thr); gain, dep = utility(g.closed.values, a)
        line.append(f"{run}: alarm@{g.step.values[a] if a is not None else '-'} gain {gain:+.2f}")
    summary.append({"signal": s, "thr": thr})
    print(f"  {s:9s} thr={thr:.4g}  " + " | ".join(line))

# ---------------- sparse replay vs sparse closed (stop-and-deploy, k per ckpt) ----------------
print("\n=== sparse real signals, k per checkpoint: alarm when median-3 of the sampled rate drops >= 0.10 below its running max;")
print("    deploy = best SAMPLED checkpoint before the alarm (sparse methods can rank).  mean over sims")
EPS = {}
for tag, run in TAGS.items():
    for f in glob.glob(f"{args.out}/eps_{tag}_*.npy"):
        EPS[(run, int(f[-7:-4]))] = np.load(f)
for run in EXPLORE + [HELD]:
    g = C[C.run == run]; steps = g.step.values; cl = g.closed.values
    if len(g) < 3:
        continue
    rep = {s: D[(D.run == run) & (D.step == s) & D.replay.notna()].replay.astype(float).values for s in steps}
    for k in (10, 20, 50):
        for kind in ("closed", "replay"):
            gains, alarms = [], 0
            for _ in range(args.nsim):
                ph = []
                for s in steps:
                    e = EPS.get((run, s)) if kind == "closed" else rep[s]
                    ph.append(rng.choice(e, min(k, len(e)), replace=False).mean() if e is not None and len(e) else np.nan)
                ph = np.array(ph); m3 = med3(ph); best, a = -1, None
                for i, v in enumerate(m3):
                    if np.isnan(v):
                        continue
                    if v <= best - .10:
                        a = i; break
                    best = max(best, v)
                upto = len(steps) if a is None else a
                dep = int(np.nanargmax(ph[:max(upto, 1)]))
                gains.append(cl[dep] - cl[-1]); alarms += a is not None
            print(f"  {run} k={k:3d} {kind:6s}: alarm {100*alarms/args.nsim:5.1f}%  gain vs last {np.mean(gains):+.3f}")
print(f"\nsaved -> {args.out}/traj_signals2.csv")
