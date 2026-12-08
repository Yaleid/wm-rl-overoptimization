"""Report figures and the beat-6 correlation test, from files already on disk (CPU only).

Reads results/rl_eval/<tag>/curve.csv (from a05) and results/rl_eval/<tag>/stepNNN/dream/replay_rm.jsonl (s09b).
Writes results/figs/*.png and prints:
  - 3-checkpoint means of closed loop per run
  - RM-fooled share per checkpoint (false successes whose real replay frames the RM scores >= 0.5)
  - Spearman correlation across all RL checkpoints: RM-fooled share vs (closed loop - SFT closed loop)

python a08_summary.py
"""
import csv, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.environ["PROJ"] + "/results"
OUT = f"{R}/figs"; os.makedirs(OUT, exist_ok=True)
RUNS = [("E22 task1 lr3e-4", "rl_t01_lr3e-4", 1, "#c0392b"), ("E27 task1 lr3e-4 seed2", "rl_t01_lr3.0e-4", 1, "#e67e22"),
        ("E24 task1 lr1e-4", "rl_t01_lr1e-4", 1, "#2471a3"), ("E23 task7 lr3e-4", "rl_t07_lr3e-4", 7, "#7d3c98")]


def curve(tag):
    p = f"{R}/rl_eval/{tag}/curve.csv"
    if not os.path.exists(p):
        return []
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(p))]
    return sorted([r for r in rows if not np.isnan(r["closed"])], key=lambda r: r["step"])


def fooled(tag, task, step):
    d = f"{R}/bon_formal/task{task:02d}" if step == 0 else f"{R}/rl_eval/{tag}/step{int(step):03d}/dream"
    p = f"{d}/replay_rm.jsonl"
    if not os.path.exists(p):
        return float("nan"), 0
    fs = [r for r in map(json.loads, open(p)) if r["dream_success"] and not r["replay_success"]]
    return (sum(r["real_rm_max"] >= 0.5 for r in fs) / len(fs) if fs else float("nan")), len(fs)


def smooth(x):
    """3-checkpoint mean over RL checkpoints only; index 0 (SFT) is kept as is and never mixed in."""
    x = np.asarray(x, float); y = x.copy()
    for i in range(1, len(x)):
        y[i] = np.nanmean(x[max(1, i - 1): i + 2])
    return y


def spearman(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ra, rb = a.argsort().argsort().astype(float), b.argsort().argsort().astype(float)
    return np.corrcoef(ra, rb)[0, 1]


fig1, ax1 = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
fig2, ax2 = plt.subplots(figsize=(5.5, 4))
fig3, ax3 = plt.subplots(figsize=(5.5, 4))
fig4, ax4 = plt.subplots(figsize=(5.5, 4))
pool_f, pool_c, pool_run = [], [], []
for label, tag, task, col in RUNS:
    rows = curve(tag)
    if not rows:
        print(f"{label}: no curve.csv"); continue
    st = np.array([r["step"] for r in rows]); d = np.array([r["d"] if r["step"] else 0.0 for r in rows])
    cl = np.array([r["closed"] for r in rows]); dr = np.array([r["dream"] for r in rows]); rp = np.array([r["replay"] for r in rows])
    sft = cl[0]
    fo = np.array([fooled(tag, task, s)[0] for s in st])
    print(f"\n== {label}  (SFT closed {sft:.3f})")
    print("step   d      dream  replay closed  closed(3-pt)  RM-fooled")
    for i in range(len(st)):
        print(f"{int(st[i]):4d} {d[i]:6.1f}  {dr[i]:.3f}  {rp[i]:.3f}  {cl[i]:.3f}   {smooth(cl)[i]:.3f}        {fo[i]:.2f}")
    ax = ax1[0] if task == 1 else ax1[1]
    ax.plot(d[1:], smooth(cl)[1:], "-", color=col, label=f"{label} closed (3-pt mean)")
    ax.scatter(d[1:], cl[1:], color=col, s=12, alpha=0.5)
    ax.plot(d[1:], smooth(dr)[1:], "--", color=col, alpha=0.6)
    ax.scatter([0], [cl[0]], color=col, marker="s", s=30); ax.scatter([0], [dr[0]], color=col, marker="s", s=30, alpha=0.5)
    ax2.plot(d[1:], smooth(dr - cl)[1:], "-o", ms=3, color=col, label=label); ax2.scatter([0], [dr[0] - cl[0]], color=col, marker="s")
    ax3.plot(st, fo, "-o", ms=3, color=col, label=label)
    m = (st > 0) & ~np.isnan(fo)
    pool_f += list(fo[m]); pool_c += list(cl[m] - sft); pool_run += [label] * int(m.sum())
    if m.sum() > 3:
        print(f"   within-run Spearman (RM-fooled vs closed): {spearman(fo[m], cl[m]):.2f}  (n={int(m.sum())})")
    ax4.scatter(fo[m], cl[m] - sft, color=col, s=18, label=label)
for a, t in zip(ax1, ["task 1", "task 7"]):
    a.axhline(0, color="none"); a.set_xlabel("d = sqrt(KL to SFT)"); a.set_title(t); a.grid(alpha=0.3)
ax1[0].set_ylabel("success (solid: real closed loop, dashed: dream)"); ax1[0].legend(fontsize=7)
fig1.tight_layout(); fig1.savefig(f"{OUT}/fig_closed_vs_d.png", dpi=150)
ax2.axhline(0, color="k", lw=0.5); ax2.set_xlabel("d"); ax2.set_ylabel("dream - closed loop (3-pt mean)"); ax2.legend(fontsize=7); ax2.grid(alpha=0.3)
fig2.tight_layout(); fig2.savefig(f"{OUT}/fig_gap_vs_d.png", dpi=150)
ax3.set_xlabel("RL step"); ax3.set_ylabel("share of false successes that fool the RM on real frames"); ax3.legend(fontsize=7); ax3.grid(alpha=0.3)
fig3.tight_layout(); fig3.savefig(f"{OUT}/fig_rm_fooled.png", dpi=150)
if len(pool_f) > 3:
    rho = spearman(pool_f, pool_c)
    rng = np.random.default_rng(0); f, c = np.array(pool_f), np.array(pool_c)
    boot = [spearman(f[i], c[i]) for i in (rng.integers(0, len(f), len(f)) for _ in range(2000))]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    print(f"\nSpearman(RM-fooled share, closed - SFT) over {len(f)} RL checkpoints: {rho:.2f} [95% bootstrap {lo:.2f}, {hi:.2f}]")
    ax4.set_title(f"Spearman rho = {rho:.2f} [{lo:.2f}, {hi:.2f}], n = {len(f)}")
    runs = np.array(pool_run)
    fd = np.array([v - f[runs == r].mean() for v, r in zip(f, runs)]); cd = np.array([v - c[runs == r].mean() for v, r in zip(c, runs)])
    print(f"Spearman after removing each run's mean (within-run only): {spearman(fd, cd):.2f}")
    print("note: checkpoints of one run are not independent, so the bootstrap CI above is too narrow; "
          "the between-run part rests on only 4 runs.")
ax4.axhline(0, color="k", lw=0.5); ax4.set_xlabel("RM-fooled share of false successes"); ax4.set_ylabel("closed loop minus SFT"); ax4.legend(fontsize=7); ax4.grid(alpha=0.3)
fig4.tight_layout(); fig4.savefig(f"{OUT}/fig_fooled_vs_real.png", dpi=150)
print(f"\nfigures in {OUT}")
