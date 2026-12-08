"""BoN curve for one or more task dirs (s07 dreams + s09 replay.jsonl).

For each start state and each N, the expected dream / real success of the sample picked
by the reward model among N random draws (Monte Carlo); then mean over states, with a
95% bootstrap interval over start states for the gap increment (gap(N) - gap(1)).
Selection score: max un-rounded RM probability if saved (rm_prob), else max of the
rounded 0/1 output (ties broken at random).

python a02_bon_curve.py $PROJ/results/bon_formal/task07 $PROJ/results/bon_formal/task02 ...
"""

import collections
import glob
import json
import os
import sys

import numpy as np

NS = [1, 2, 4, 8, 16, 32]
rng = np.random.default_rng(0)


def load(d):
    rep = {}
    for name in ("replay.jsonl", "replay_rm.jsonl"):
        if os.path.exists(f"{d}/{name}"):
            for l in open(f"{d}/{name}"):
                x = json.loads(l)
                rep[x["file"]] = x["replay_success"]
    by = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{d}/i*_k*.npz")):
        n = os.path.basename(f)
        if n not in rep:
            continue
        z = np.load(f, allow_pickle=True)
        score = float(z["rm_prob"].max()) if "rm_prob" in z.files else float(z["rm_scores"].max())
        by[int(z["index"])].append((score, bool(z["dream_success"]), bool(rep[n])))
    return by


def per_state(by):
    """{state: {N: (E[dream_sel], E[real_sel])}}"""
    out = {}
    for i, L in by.items():
        sc = np.array([x[0] for x in L]); dm = np.array([x[1] for x in L]); rl = np.array([x[2] for x in L])
        out[i] = {}
        for N in NS:
            if len(L) < N:
                continue
            ds = rs = 0.0
            for _ in range(400):
                idx = rng.choice(len(L), N, replace=False)
                s = sc[idx] + rng.random(N) * 1e-9  # random tie-break
                j = idx[np.argmax(s)]
                ds += dm[j]; rs += rl[j]
            out[i][N] = (ds / 400, rs / 400)
    return out


def report(label, ps):
    states = sorted(ps)
    print(f"\n== {label}: {len(states)} start states")
    print("  N    d      dream   real    gap     gap-incr [95% CI]")
    for N in NS:
        S = [i for i in states if N in ps[i] and 1 in ps[i]]
        if not S:
            continue
        g = np.array([ps[i][N][0] - ps[i][N][1] for i in S]); g1 = np.array([ps[i][1][0] - ps[i][1][1] for i in S])
        inc = g - g1
        boot = [inc[rng.integers(0, len(S), len(S))].mean() for _ in range(2000)]
        d = np.sqrt(max(np.log(N) - (N - 1) / N, 0))
        dm = np.mean([ps[i][N][0] for i in S]); rl = np.mean([ps[i][N][1] for i in S])
        print(f"  {N:<4d} {d:.2f}   {dm:.3f}   {rl:.3f}   {dm-rl:+.3f}  {inc.mean():+.3f} "
              f"[{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]")


pooled = {}
for d in sys.argv[1:]:
    by = load(d)
    if not by:
        print(f"\n== {d}: no replayed sequences yet"); continue
    n = sum(len(v) for v in by.values())
    flat = [x for v in by.values() for x in v]
    dm = np.mean([x[1] for x in flat]); rl = np.mean([x[2] for x in flat])
    fs = np.mean([x[1] and not x[2] for x in flat]); fn = np.mean([x[2] and not x[1] for x in flat])
    print(f"\n#### {os.path.basename(d)}: {n} sequences | dream {dm:.3f} real {rl:.3f} "
          f"| false-success {fs:.3f} missed-success {fn:.3f}")
    ps = per_state(by)
    report(os.path.basename(d), ps)
    pooled.update({(d, k): v for k, v in ps.items()})
if len(sys.argv) > 2:
    report("pooled", pooled)
