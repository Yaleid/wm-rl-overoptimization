"""BoN with the rounded (0/1) reward model: exact d, exploration/confirmation split, d*.

Why: the reward model's output is rounded to 0/1, so best-of-N in practice means
"if any of the N dreams succeeds, take one of the successful ones at random".
The analytic log N - (N-1)/N is only an upper bound on KL (it assumes no ties).
For a start state where a dream succeeds with probability p, this selection gives
    q(N) = 1 - (1 - p)^N                      (probability the pick is a dream success)
    KL   = q log(q/p) + (1-q) log((1-q)/(1-p)) (exact, trajectory level)
    real = q * P(real | dream ok) + (1-q) * P(real | dream fail)
all computed in closed form from the M=32 samples (no Monte Carlo). N may be any real
number >= 1, which gives a fine grid of d for locating d*.

Split (frozen on first run, saved to --split): within each task, trials are stratified by
the closed-loop (256 steps, gripper open) success of that trial, then alternately assigned
to explore / confirm in trial order. Uses only closed-loop data, never dream or replay results.

Note: per state, gap(N) - gap(1) = (q(N) - p) * (1 - [P(real|dream ok) - P(real|dream fail)]).
So with a 0/1 reward model the gap grows from d = 0 whenever any false success exists, and
real success can only fall if P(real|dream ok) < P(real|dream fail). The script prints that
difference ("selection efficiency") per group.

d*: smallest d on the grid where the 95% bootstrap CI of the gap increment is above 0 and
stays above 0 for every larger d -- found on the explore half, then checked on confirm.

python a03_exact_d.py --eval-log $PROJ/logs/job_A.log --split $PROJ/results/split.json \
    --csv $PROJ/results/bon_exact.csv $PROJ/results/bon_formal/task07 ... task09
"""

import argparse
import collections
import glob
import json
import os
import re

import numpy as np

MAIN = {7, 2, 1, 5}
NGRID = [1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 6, 8, 12, 16, 24, 32]
rng = np.random.default_rng(0)

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--eval-log", required=True, help="log with '[libero eval] task_id=.., trial_id=.., success=..'")
ap.add_argument("--split", required=True, help="split.json (created once, then reused)")
ap.add_argument("--csv", default=None)
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()

# ---------- split ----------
closed = collections.defaultdict(dict)
for line in open(a.eval_log):
    m = re.search(r"task_id=(\d+), trial_id=(\d+), success=(True|False)", line)
    if m:
        closed[int(m[1])][int(m[2])] = m[3] == "True"
if os.path.exists(a.split):
    split = {int(k): v for k, v in json.load(open(a.split)).items()}
    print(f"split loaded (frozen): {a.split}")
else:
    split = {}
    for t, d in closed.items():
        e, c = [], []
        for stratum in (True, False):
            trials = sorted(r for r, ok in d.items() if ok == stratum)
            for j, r in enumerate(trials):
                (e if j % 2 == 0 else c).append(r)
        split[t] = {"explore": sorted(e), "confirm": sorted(c)}
    json.dump(split, open(a.split, "w"), indent=1)
    print(f"split created and frozen: {a.split}")


def half_of(task, trial):
    return "explore" if trial in split[task]["explore"] else "confirm"


# ---------- per-state sufficient statistics ----------
def load(d):
    rep = {}
    for name in ("replay.jsonl", "replay_rm.jsonl"):
        if os.path.exists(f"{d}/{name}"):
            for l in open(f"{d}/{name}"):
                x = json.loads(l)
                rep[x["file"]] = x["replay_success"]
    st = collections.defaultdict(lambda: [0, 0, 0, 0])  # n, dream_ok, real&dream_ok, real&dream_fail
    for f in glob.glob(f"{d}/i*_k*.npz"):
        n = os.path.basename(f)
        if n not in rep:
            continue
        z = np.load(f, allow_pickle=True)
        i, ds, rs = int(z["index"]), bool(z["dream_success"]), bool(rep[n])
        s = st[i]; s[0] += 1; s[1] += ds; s[2] += rs and ds; s[3] += rs and not ds
    return st


def curve(n, k, r1, r0, N):
    """per-state arrays -> (q, real, kl) at selection strength N"""
    p = k / n
    a1 = np.divide(r1, k, out=np.zeros_like(p), where=k > 0)          # P(real | dream ok)
    a0 = np.divide(r0, n - k, out=np.zeros_like(p), where=(n - k) > 0)  # P(real | dream fail)
    q = 1 - (1 - p) ** N
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(q > 0, q * np.log(q / p), 0.0)
        t0 = np.where(q < 1, (1 - q) * np.log((1 - q) / (1 - p)), 0.0)
    kl = np.where((p > 0) & (p < 1), t1 + t0, 0.0)
    return q, q * a1 + (1 - q) * a0, kl


rows, out = [], []
data = {}
for d in a.dirs:
    task = int(re.search(r"task(\d+)", d)[1])
    for i, s in load(d).items():
        data[(task, i)] = s
print(f"{len(data)} start states with replay data")


def report(label, keys):
    if not keys:
        return
    arr = np.array([data[k] for k in keys], dtype=float)
    n, k, r1, r0 = arr.T
    q1, real1, _ = curve(n, k, r1, r0, 1)
    gap1 = q1 - real1
    ok = (k > 0) & (k < n)
    eff = (r1[ok] / k[ok] - r0[ok] / (n[ok] - k[ok])).mean() if ok.any() else float("nan")
    print(f"\n== {label}: {len(keys)} start states | selection efficiency "
          f"P(real|dream ok) - P(real|dream fail) = {eff:.3f} (over {ok.sum()} states with mixed outcomes)")
    print("  N      d(exact) d(bound)  dream   real    gap-incr [95% CI]")
    dstar = None; ok_from = None
    res = []
    for N in NGRID:
        q, real, kl = curve(n, k, r1, r0, N)
        inc = (q - real) - gap1
        idx = rng.integers(0, len(keys), (a.boot, len(keys)))
        boot = inc[idx].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        d_exact = np.sqrt(kl.mean())
        d_bound = np.sqrt(max(np.log(N) - (N - 1) / N, 0))
        res.append((N, d_exact, lo))
        print(f"  {N:<6g} {d_exact:6.3f}   {d_bound:6.3f}   {q.mean():.3f}   {real.mean():.3f}   "
              f"{inc.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        out.append(dict(group=label, N=N, d_exact=d_exact, d_bound=d_bound, dream=q.mean(), real=real.mean(),
                        gap_incr=inc.mean(), ci_lo=lo, ci_hi=hi, n_states=len(keys)))
    for j in range(1, len(res)):
        if all(r[2] > 0 for r in res[j:]):
            dstar = res[j][1]; ok_from = res[j][0]; break
    reals = [o["real"] for o in out[-len(NGRID):]]
    jpk = int(np.argmax(reals))
    print(f"  d* = {dstar if dstar is None else round(dstar, 3)} (first N={ok_from});  "
          f"real peaks at N={NGRID[jpk]}, d={res[jpk][1]:.3f}, real={reals[jpk]:.3f}")
    return dstar


tasks = sorted({t for t, _ in data})
for half in ("explore", "confirm", "all"):
    print(f"\n################ {half.upper()} ################")
    sel = lambda t, i: half == "all" or half_of(t, i % 50) == half
    for t in tasks:
        report(f"{half} task{t:02d}", [kk for kk in data if kk[0] == t and sel(*kk)])
    report(f"{half} MAIN", [kk for kk in data if kk[0] in MAIN and sel(*kk)])
    report(f"{half} ALL", [kk for kk in data if sel(*kk)])

if a.csv:
    import csv
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print(f"\nwrote {a.csv}")
