#!/usr/bin/env python
"""a09: ⑦ candidate-signal table + sparse-real-eval simulation (CPU only).
usage: python scripts_v5/a09_signals.py [--tags t1,t2,...] [--out results/signals]
"""
import argparse, glob, os, re, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/rl_eval")
ap.add_argument("--tags", default="rl_t01_lr3e-4,rl_t07_lr3e-4,rl_t01_lr1e-4,rl_t01_lr3.0e-4")
ap.add_argument("--logs", default="logs")
ap.add_argument("--out", default="results/signals")
ap.add_argument("--drop", type=float, default=0.10)
ap.add_argument("--nsim", type=int, default=2000)
ap.add_argument("--smooth", default="median", choices=["mean", "median"])
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
TAGS = args.tags.split(",")
NAME = {"rl_t01_lr3e-4": "E22", "rl_t07_lr3e-4": "E23", "rl_t01_lr1e-4": "E24",
        "rl_t01_lr3.0e-4": "E27", "rl_t01_lr3.00e-4": "E28", "rl_t01_lr1.0e-4": "E29", "rl_t01_lr3.000e-4": "E30", "rl_t01_lr3.0000e-4": "E31"}
rng = np.random.default_rng(0)

# ---------- closed-loop per-episode ----------
EP = re.compile(r"task_id=(\d+), trial_id=(\d+), success=(True|False)")
def closed_eps(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "closed_r*.log"))):
        seen = {}
        for m in EP.finditer(open(f, errors="ignore").read()):
            key = (m.group(1), m.group(2))
            if key not in seen:
                seen[key] = m.group(3) == "True"
        out += list(seen.values())
    return np.array(out, dtype=float)

# ---------- dream signals ----------
def load_dreams(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "dream", "*.npz"))):
        z = np.load(f, allow_pickle=True)
        rows.append({k: z[k] for k in ("index", "sample", "actions", "rm_prob",
                                       "chunk_logp_cur", "dream_success", "kl_traj") if k in z.files})
    return rows

def ref_range(tag):
    cands = [os.path.join(args.root, t, "step000") for t in [tag] + TAGS]
    cands += sorted(glob.glob(os.path.join(args.root, tag, "step[0-9][0-9][0-9]")))
    for d in cands:
        rows = load_dreams(d) if os.path.isdir(d) else []
        if rows:
            A = np.concatenate([r["actions"] for r in rows])
            return np.quantile(A, 0.01, 0), np.quantile(A, 0.99, 0), d
    return None, None, None

def dream_sig(rows, lo, hi):
    if not rows:
        return {}
    A = np.stack([r["actions"] for r in rows])            # N,T,7
    P = np.stack([r["rm_prob"] for r in rows])            # N,T
    S = np.array([bool(r["dream_success"]) for r in rows])
    first = [np.argmax(p >= .5) / len(p) if (p >= .5).any() else np.nan for p in P]
    s = {
        "d": float(np.sqrt(np.mean([float(r["kl_traj"]) for r in rows]))),
        "dream_sr": S.mean(),
        "rm_peak": P.max(1).mean(),
        "rm_frac": (P >= .5).mean(),
        "rm_first": np.nanmean(np.array(first)[S]) if S.any() else np.nan,
        "rm_hesit": ((P.max(1) > .3) & (P.max(1) < .7)).mean(),
        "logp": np.mean([r["chunk_logp_cur"].mean() for r in rows]),
        "jerk": np.abs(np.diff(A[:, :, :6], axis=1)).mean(),
        "grip_sw": (np.abs(np.diff(np.sign(A[:, :, 6]), axis=1)) > 0).sum(1).mean(),
    }
    if lo is not None:
        s["act_ood"] = ((A[:, :, :6] < lo[:6]) | (A[:, :, :6] > hi[:6])).mean()
    # within-init uniformity / diversity across the k samples
    by = {}
    for r, a in zip(rows, A):
        by.setdefault(int(r["index"]), []).append((bool(r["dream_success"]), a))
    grp = [g for g in by.values() if len(g) > 1]
    if grp:
        s["k_uniform"] = np.mean([len({x[0] for x in g}) == 1 for g in grp])
        s["k_divers"] = np.mean([np.stack([x[1] for x in g])[:, :, :6].std(0).mean() for g in grp])
    return s

# ---------- RL training-log metrics ----------
KV = re.compile(r"([A-Za-z_][\w/]*)=(-?[\d.]+(?:e[-+]?\d+)?|nan|inf)")
WANT = ("actor/approx_kl", "actor/clip_fraction", "actor/grad_norm", "actor/clipped_ratio")
GS = re.compile(r"Global Step:\s*(\d+)\s*/")
def rl_log_table():
    """records keyed by the last 'Global Step: n/N' progress line seen before each metric table"""
    recs = {}
    for f in sorted(glob.glob(os.path.join(args.logs, "n_rl*.log")) +
                    glob.glob(os.path.join(args.logs, "job_rlresume.log"))):
        txt = open(f, errors="ignore").read()
        m = re.search(r"rl_t0\d_lr[0-9.]+e-\d", txt)
        if not m:
            continue
        tag, cur_step, pts = m.group(0), None, {}
        for line in txt.splitlines():
            g = GS.search(line)
            if g:
                cur_step = int(g.group(1))
            if cur_step is None:
                continue
            for k, v in KV.findall(line):
                if k in WANT:
                    try:
                        pts.setdefault(cur_step, {})[k] = float(v)
                    except ValueError:
                        pass
        print(f"  [rl-log] {tag} {os.path.basename(f)} steps={min(pts) if pts else None}-{max(pts) if pts else None} n={len(pts)}")
        recs.setdefault(tag, {}).update(pts)   # later files (resumes) overwrite same steps
    return recs

def rl_metrics(recs, tag):
    if tag not in recs or not recs[tag]:
        return None
    return pd.DataFrame.from_dict(recs[tag], orient="index").reindex(columns=list(WANT)).sort_index()

# ---------- build table ----------
recs = rl_log_table()
tab = []
for tag in TAGS:
    lo, hi, rt = ref_range(tag)
    print(f"{tag} ({NAME.get(tag, '?')}): action ref = {rt}")
    rlm = rl_metrics(recs, tag)
    for d in sorted(glob.glob(os.path.join(args.root, tag, "step[0-9][0-9][0-9]"))):
        st = int(d[-3:])
        eps = closed_eps(d)
        row = {"run": NAME.get(tag, tag), "tag": tag, "step": st,
               "closed": eps.mean() if len(eps) else np.nan, "n_ep": len(eps)}
        row.update(dream_sig(load_dreams(d), lo, hi))
        if rlm is not None and st > 0:
            w = rlm[(rlm.index > st - 10) & (rlm.index <= st)]
            for k in WANT:
                row[k.split("/")[-1]] = w[k].mean() if len(w) else np.nan
        tab.append(row); EPS = None
        np.save(os.path.join(args.out, f"eps_{tag}_{st:03d}.npy"), eps)
T = pd.DataFrame(tab).sort_values(["run", "step"])
T.to_csv(os.path.join(args.out, "signals.csv"), index=False)

# ---------- labels ----------
def trailing3(x):
    r = pd.Series(x).rolling(3, min_periods=3)
    return (r.median() if args.smooth == "median" else r.mean()).values

def first_drop(steps, c3, drop):
    best = -np.inf
    for s, v in zip(steps, c3):
        if np.isnan(v):
            continue
        if v <= best - drop:
            return s
        best = max(best, v)
    return None

R = T[T.step > 0].copy()
R["closed3"] = R.groupby("run")["closed"].transform(lambda x: trailing3(x.values))
pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
print("\n=== per-checkpoint table (step>0) ===")
print(R.drop(columns=["tag"]).to_string(index=False))
print(f"\n=== label ({args.smooth}): trailing-3 closed drop >= {args.drop} below running max ===")
for r, g in R.groupby("run"):
    print(f"  {r}: first drop at step {first_drop(g.step.values, g.closed3.values, args.drop)}")

# ---------- signal vs closed (within run) ----------
sigs = [c for c in R.columns if c not in ("run", "tag", "step", "closed", "closed3", "n_ep")]
print("\n=== per-run Spearman(signal, closed3); 'part|d' = after regressing out d within run ===")
out = []
for s in sigs:
    rowo = {"signal": s}
    for r, g in R.groupby("run"):
        g = g.dropna(subset=["closed3", s, "d"])
        if len(g) >= 4 and g[s].nunique() > 1:
            rowo[r] = g[s].rank().corr(g.closed3.rank())
            if s != "d" and g.d.nunique() > 1:
                X = np.c_[np.ones(len(g)), g.d.values]
                rs = g[s].values - X @ np.linalg.lstsq(X, g[s].values, rcond=None)[0]
                rc = g.closed3.values - X @ np.linalg.lstsq(X, g.closed3.values, rcond=None)[0]
                rowo[r + "|d"] = pd.Series(rs).rank().corr(pd.Series(rc).rank())
    out.append(rowo)
C = pd.DataFrame(out).set_index("signal")
print(C.to_string())
C.to_csv(os.path.join(args.out, "signal_corr.csv"))
print("  NOTE: ~8-18 autocorrelated ckpts per run; look for SIGN CONSISTENCY across runs, not size.")

# ---------- sparse real-eval simulation ----------
print(f"\n=== sparse real eval: k episodes / ckpt, trailing-3 drop rule ({args.nsim} sims) ===")
print("  alarm% = P(rule fires); kept = true closed of ckpt you keep "
      "(best sampled single ckpt up to alarm, else up to end)")
sim = []
for r, g in R.groupby("run"):
    steps = g.step.values
    E = [np.load(os.path.join(args.out, f"eps_{t}_{s:03d}.npy")) for t, s in zip(g.tag, steps)]
    truth = g.closed.values
    for k in (10, 20, 50, 100, 200):
        al, st_a, kept = 0, [], []
        for _ in range(args.nsim if k < 200 else 1):
            ph = np.array([rng.choice(e, min(k, len(e)), replace=False).mean() if len(e) else np.nan for e in E])
            c3 = trailing3(ph)
            a = first_drop(steps, c3, args.drop)
            upto = len(steps) if a is None else int(np.where(steps == a)[0][0]) + 1
            idx = int(np.nanargmax(ph[:upto]))      # keep best *sampled* ckpt seen before stopping
            kept.append(truth[idx])
            if a is not None:
                al += 1; st_a.append(a)
        n = args.nsim if k < 200 else 1
        sim.append({"run": r, "k": k, "alarm%": 100 * al / n,
                    "med_alarm_step": np.median(st_a) if st_a else np.nan,
                    "kept_true": np.mean(kept), "best_true": truth.max(), "last_true": truth[-1],
                    "real_eps_used": k * len(steps)})
S = pd.DataFrame(sim)
print(S.to_string(index=False))
S.to_csv(os.path.join(args.out, "sparse_eval.csv"), index=False)
print(f"\nsaved -> {args.out}/signals.csv, signal_corr.csv, sparse_eval.csv")
