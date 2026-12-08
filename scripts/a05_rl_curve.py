"""Beat 5: dream vs real success along an RL run, against d = sqrt(KL to the SFT policy).

For each evaluated checkpoint in results/rl_eval/<tag>/stepNNN:
  dream   = Wan dream success (4 per start state)        dream/*.npz
  replay  = the same dream actions in LIBERO, open loop  dream/replay.jsonl
  closed  = the policy acting in LIBERO (4 per state)     closed.log
  KL      = mean over dreams of sum_t [log pi(a_t|s_t) - log pi_SFT(a_t|s_t)] for the sampled actions
            (trajectory level, on dream states); d = sqrt(KL)
Step 000 is the SFT policy: dreams from results/bon_formal/taskTT (32 per state), KL = 0.
Intervals: 95% bootstrap over the 50 start states.

python a05_rl_curve.py --tag rl_t01_lr3e-4 --task 1
"""
import argparse, collections, glob, json, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--task", type=int, required=True)
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
R = os.environ["PROJ"] + "/results"
rng = np.random.default_rng(0)


def dream_stats(d):
    rep = {}
    if os.path.exists(f"{d}/replay.jsonl"):
        rep = {json.loads(l)["file"]: json.loads(l)["replay_success"] for l in open(f"{d}/replay.jsonl")}
    by = collections.defaultdict(list)
    kls = []
    for f in glob.glob(f"{d}/i*_k*.npz"):
        n = os.path.basename(f)
        if n not in rep:
            continue
        z = np.load(f, allow_pickle=True)
        by[int(z["index"])].append((bool(z["dream_success"]), bool(rep[n])))
        if "kl_traj" in z.files:
            kls.append(float(z["kl_traj"]))
    return by, kls


def closed_stats(log):
    by = collections.defaultdict(list)
    if os.path.exists(log):
        for line in open(log):
            m = re.search(r"task_id=(\d+), trial_id=(\d+), success=(True|False)", line)
            if m:
                by[int(m[1]) * 50 + int(m[2])].append(m[3] == "True")
    return by


def mean_ci(per_state):
    """per_state: {state: [values]} -> mean over states of state means, with bootstrap CI."""
    if not per_state:
        return float("nan"), float("nan"), float("nan")
    v = np.array([np.mean(x) for x in per_state.values()], float)
    b = v[rng.integers(0, len(v), (a.boot, len(v)))].mean(1)
    return v.mean(), *np.percentile(b, [2.5, 97.5])


EV = f"{R}/rl_eval/{a.tag}"
steps = sorted(int(re.search(r"step(\d+)", p)[1]) for p in glob.glob(f"{EV}/step*"))
print(f"{a.tag}, task {a.task}: {len(steps)} evaluated steps")
print("step   n_dream   KL     d     | dream [CI]            replay [CI]           closed [CI]           "
      "| dream-replay  dream-closed")
rows = []
for s in steps:
    d = f"{EV}/step{s:03d}"
    if s == 0:
        by, kls = dream_stats(f"{R}/bon_formal/task{a.task:02d}"); kls = [0.0]
    else:
        by, kls = dream_stats(f"{d}/dream")
    cl = closed_stats(f"{d}/closed.log")
    dm = mean_ci({k: [x[0] for x in v] for k, v in by.items()})
    rp = mean_ci({k: [x[1] for x in v] for k, v in by.items()})
    cs = mean_ci(cl)
    kl = float(np.mean(kls)) if kls else float("nan")
    dd = np.sqrt(max(kl, 0)) if kls else float("nan")
    n = sum(len(v) for v in by.values())
    f = lambda m: f"{m[0]:.3f} [{m[1]:.2f},{m[2]:.2f}]"
    print(f"{s:4d}   {n:5d}   {kl:6.2f} {dd:5.2f} | {f(dm)}   {f(rp)}   {f(cs)}   | {dm[0]-rp[0]:+.3f}        {dm[0]-cs[0]:+.3f}")
    rows.append(dict(step=s, n_dream=n, kl=kl, d=dd, dream=dm[0], dream_lo=dm[1], dream_hi=dm[2],
                     replay=rp[0], replay_lo=rp[1], replay_hi=rp[2], closed=cs[0], closed_lo=cs[1], closed_hi=cs[2],
                     n_closed=sum(len(v) for v in cl.values())))
if rows:
    import csv
    out = f"{EV}/curve.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}")
