"""Summarize the overnight D6 (RM on real replay frames) and D7 (Wan re-run, new seed) results."""
import glob, json, os, collections
import numpy as np
R = os.environ["PROJ"] + "/results"
TASKS = [7, 2, 1, 5, 0, 8, 9]

print("=" * 30, "D6: RM scores real replay frames", "=" * 30)
print("task   n   real  mismatch | RM fires on real frames (max>=0.5): given real ok / given real fail"
      " | false successes: RM fires on real")
for t in TASKS:
    p = f"{R}/bon_formal/task{t:02d}/replay_rm.jsonl"
    if not os.path.exists(p):
        print(f"{t:<4} missing"); continue
    rs = [json.loads(l) for l in open(p)]
    real = np.array([r["replay_success"] for r in rs]); dream = np.array([r["dream_success"] for r in rs])
    fire = np.array([r["real_rm_max"] >= 0.5 for r in rs]); mm = sum(r.get("mismatch_vs_replay_jsonl", False) for r in rs)
    fs = dream & ~real
    f = lambda m: f"{fire[m].mean():.2f} ({m.sum()})" if m.any() else "  -  "
    print(f"{t:<4} {len(rs):5d} {real.mean():.3f} {mm:5d}    | {f(real):>12} / {f(~real):>12}       | {f(fs)}")

print("\n" + "=" * 30, "WM re-run of the same actions", "=" * 30)
print("run           task   n   dream(old) dream(new) agree | true-success kept | false-success kept")
for run in sorted(glob.glob(f"{R}/wm_replay/*_s*")):
    if "smoke" in run:
        continue
    for t in TASKS:
        fs_new = sorted(glob.glob(f"{run}/task{t:02d}/i*_k*.npz"))
        if not fs_new:
            continue
        rp = f"{R}/bon_formal/task{t:02d}/replay.jsonl"
        rep = {json.loads(l)["file"]: json.loads(l)["replay_success"] for l in open(rp)} if os.path.exists(rp) else {}
        old_ok, new_ok, ts, fsk = [], [], [], []
        for f in fs_new:
            name = os.path.basename(f); z = np.load(f)
            o, n = bool(z["src_dream_success"]), bool(z["dream_success"])
            old_ok.append(o); new_ok.append(n)
            if o and name in rep:
                (ts if rep[name] else fsk).append(n)
        old_ok, new_ok = np.array(old_ok), np.array(new_ok)
        m = lambda L: f"{np.mean(L):.2f} ({len(L)})" if L else "  -  "
        print(f"{os.path.basename(run):<13} {t:<4} {len(fs_new):4d}   {old_ok.mean():.3f}      {new_ok.mean():.3f}   "
              f"{(old_ok == new_ok).mean():.3f} | {m(ts):>16}  | {m(fsk)}")

print("\n" + "=" * 30, "pairs", "=" * 30)
idx = f"{R}/pairs/index.csv"
if os.path.exists(idx):
    import csv
    c = collections.Counter((r["task"], r["category"]) for r in csv.DictReader(open(idx)))
    for k in sorted(c): print(k, c[k])
