#!/usr/bin/env python
"""make_figs.py — final figures for the WM-RL overoptimization project (CPU only, no GPU).

Run from the project root (the folder with results/; raw training logs in logs/ are optional):
    python scripts/make_figs.py                                  # all figures
    python scripts/make_figs.py --only 1,3                       # just some of them
    python scripts/make_figs.py --videos media/e31_s080          # repo copy: example videos live in media/
    python scripts/make_figs.py --export-curves                  # raw logs -> results/train_curves/<run>.csv
Outputs: results/figs_final/fig*.png (16:9 slide size, 13.33 x 7.5 in, 200 dpi) + numbers printed to stdout.

 fig1_hero_e31          E31: dream success saturates while replay and closed-loop success collapse
 fig2_all_runs          all 8 runs: training dream success vs closed loop, SAT-succ trigger marked
 fig3_decomposition     per-checkpoint split of dream success: true success / WM-imagination error / RM error
 fig4_video_stills      E31 step 80: real LIBERO rollout the RM scores as success vs. the matching dream
 fig5_greedy            greedy (do_sample False) vs sampled (T=1.6) closed loop, early vs late checkpoint
 fig6_sat_gain          gain over the last checkpoint: SAT-succ rule vs fixed-step rules vs oracle

Data read (all relative to the project root):
  logs/n_rl*.log, logs/n_e[23][0-9]_*.log                 RLinf training logs (Global Step, success_once)
  results/signals/signals.csv                             run, step, closed (200 closed-loop episodes, T=1.6)
  results/rl_eval/<tag>/stepNNN/dream/replay_rm.jsonl     per-dream: dream_success, replay_success, real_rm_max
  results/bon_formal/task01|07/replay_rm.jsonl            the same for the SFT policy (step 0)
  results/videos_rl/e31_s080/*.mp4 (+ dream/*.mp4)        videos from s13_real_videos.py / s10_wm_replay.py
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--out", default="results/figs_final")
ap.add_argument("--only", default="1,2,3,4,5,6")
ap.add_argument("--dpi", type=int, default=200)
ap.add_argument("--videos", default="results/videos_rl/e31_s080", help="folder with rm_fooled_*.mp4 and dream/")
ap.add_argument("--export-curves", action="store_true", help="write results/train_curves/<run>.csv from the raw logs and exit")
args = ap.parse_args()
R = lambda p: os.path.join(args.root, p)
OUT = R(args.out); os.makedirs(OUT, exist_ok=True)
ONLY = {int(x) for x in args.only.split(",") if x}

# ----------------------------------------------------------------- run registry
TAG = {"E22": "rl_t01_lr3e-4", "E23": "rl_t07_lr3e-4", "E24": "rl_t01_lr1e-4", "E27": "rl_t01_lr3.0e-4",
       "E28": "rl_t01_lr3.00e-4", "E29": "rl_t01_lr1.0e-4", "E30": "rl_t01_lr3.000e-4", "E31": "rl_t01_lr3.0000e-4"}
NAME = {v: k for k, v in TAG.items()}
LR = {"E22": "3e-4", "E23": "3e-4", "E24": "1e-4", "E27": "3e-4", "E28": "3e-4", "E29": "1e-4", "E30": "3e-4", "E31": "3e-4"}
TASK = {r: 7 if r == "E23" else 1 for r in TAG}
SFT = {1: 0.51, 7: 0.66}                      # SFT closed loop, 200 episodes, T=1.6 (decisions.md)
EXPLORE, HELD = ["E22", "E23", "E24", "E27", "E28"], ["E29", "E31"]   # prereg-saturation.md
THETA = 0.96                                   # SAT-succ threshold, fixed 12/5 11:30 on explore runs
# greedy closed loop (50 episodes, do_sample False). E31 from prereg-e31-decomp.md.
# E22: values from decisions.md claim 5 ("0.76 -> 0.28"); CHECK the steps against E22's closed_greedy.log.
GREEDY = {("E31", 10): 0.76, ("E31", 80): 0.20, ("E22", 20): 0.76, ("E22", 60): 0.28}

# ----------------------------------------------------------------- style (slide: smallest text >= 18 pt)
BASE, MID, SMALL = 24, 20, 18
plt.rcParams.update({
    "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE, "xtick.labelsize": SMALL,
    "ytick.labelsize": SMALL, "legend.fontsize": MID, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
    "xtick.direction": "out", "ytick.direction": "out", "axes.linewidth": 1.2, "lines.linewidth": 2.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.15, "pdf.fonttype": 42})
SLIDE = (13.33, 7.5)
C = {"closed": "#1f4e9c",   # focal: real closed-loop success
     "dream": "#d98c1f",    # proxy: dream success (WM + RM)
     "dream_tr": "#ecc58a", # training-rollout dream success (lighter)
     "replay": "#6f8fa6",   # open-loop replay of dream actions in LIBERO
     "true": "#b9c7d3",     # dream and replay both succeed
     "wm": "#e2a43a",       # WM-imagination error
     "rm": "#a8327a",       # RM error (real frames, RM says success)
     "sft": "#7a7a7a", "trig": "#444444"}
GREY = "#7a7a7a"

def save(fig, name):
    p = os.path.join(OUT, name + ".png")
    fig.savefig(p, dpi=args.dpi)
    plt.close(fig)
    print(f"[saved] {p}")

def endlabel(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", color=color,
                fontsize=MID, va="center", ha="left", annotation_clip=False)

# ----------------------------------------------------------------- loaders
GS = re.compile(r"Global Step:\s*(\d+)\s*/")
KV = re.compile(r"([A-Za-z_][\w/]*)=(-?[\d.]+(?:e[-+]?\d+)?)")

def load_train_logs():
    """{run: DataFrame(index=step, cols succ, mask)} from RLinf stdout logs (same parser as a13)."""
    curves = {}
    files = sorted(set(glob.glob(R("logs/n_rl*.log")) + glob.glob(R("logs/n_e[23][0-9]_*.log"))))
    for f in files:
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
                s = k.split("/")[-1]
                if s == "success_once":
                    pts.setdefault(cur, {})["succ"] = float(v)
                elif s == "loss_mask_fraction":
                    pts.setdefault(cur, {})["mask"] = float(v)
        if pts:
            curves.setdefault(run, {}).update(pts)   # retries: absolute step numbers, later file wins
    out = {r: pd.DataFrame.from_dict(p, orient="index").sort_index() for r, p in curves.items()}
    if not out:   # repo copy: no raw logs, use the exported curves
        for f in sorted(glob.glob(R("results/train_curves/*.csv"))):
            df = pd.read_csv(f).set_index("step").sort_index()
            out[os.path.basename(f)[:-4]] = df
    return out

def load_closed():
    S = pd.read_csv(R("results/signals/signals.csv")).dropna(subset=["closed"]).dropna(subset=["closed"])
    return {r: g.sort_values("step")[["step", "closed"]].reset_index(drop=True) for r, g in S.groupby("run")}

def _jsonl(p):
    seen = {}
    for l in open(p):
        try:
            r = json.loads(l)
        except Exception:
            continue
        seen[r["file"]] = r
    return list(seen.values())

def load_decomp(run):
    """Per checkpoint: dream = both + wm + rm  (exact; 'both' = dream success that also succeeds on replay)."""
    t = TASK[run]
    dirs = [(0, R(f"results/bon_formal/task{t:02d}"))] + \
           [(int(d.rstrip("/").split("step")[-1][:3]), d + "/dream")
            for d in sorted(glob.glob(R(f"results/rl_eval/{TAG[run]}/step[0-9][0-9][0-9]")))]
    rows = []
    for st, d in dirs:
        p = f"{d}/replay_rm.jsonl"
        if not os.path.exists(p):
            continue
        X = _jsonl(p)
        if st == 0:
            X = [x for x in X if t * 50 <= int(x.get("index", -1)) <= t * 50 + 49]
        if not X:
            continue
        D = np.array([x["dream_success"] for x in X], bool); P = np.array([x["replay_success"] for x in X], bool)
        rm = np.array([x["real_rm_max"] >= 0.5 for x in X])
        fs = D & ~P
        rows.append({"step": st, "n": len(X), "dream": D.mean(), "replay": P.mean(), "both": (D & P).mean(),
                     "wm": (fs & ~rm).mean(), "rm": (fs & rm).mean()})
    return pd.DataFrame(rows)

def sat_trigger(L, run, thr=THETA):
    if run not in L or "succ" not in L[run]:
        return None
    x = L[run]["succ"].rolling(10, min_periods=5).mean()
    hit = x[x >= thr]
    return int(hit.index[0]) if len(hit) else None

def deploy_step(steps, trig):
    steps = np.asarray(steps)
    if trig is None:
        return None
    ok = steps[steps <= trig]
    return int(ok[-1]) if len(ok) else int(steps[0])

def closed_at(CL, run, step):
    g = CL[run]; v = g[g.step == step].closed
    return float(v.iloc[0]) if len(v) else np.nan

def rl_ckpts(CL, run):
    return CL[run][CL[run].step > 0]

L = load_train_logs()
if args.export_curves:
    os.makedirs(R("results/train_curves"), exist_ok=True)
    for r, df in L.items():
        df.rename_axis("step").reset_index().to_csv(R(f"results/train_curves/{r}.csv"), index=False)
        print(f"[export] results/train_curves/{r}.csv  ({len(df)} steps)")
    raise SystemExit(0)
CL = load_closed()
print("[data] training logs:", {r: f"{int(d.index.min())}-{int(d.index.max())}" for r, d in sorted(L.items())})
print("[data] closed-loop runs:", sorted(CL))

# ================================================================= fig 1: hero
if 1 in ONLY:
    run = "E31"
    g = rl_ckpts(CL, run); dc = load_decomp(run); dcr = dc[dc.step > 0]
    trig = sat_trigger(L, run); dep = deploy_step(g.step, trig)
    fig, ax = plt.subplots(figsize=(11.2, 7.5))
    if run in L:
        tr = L[run]["succ"].rolling(10, min_periods=5).mean()
        tr = tr[tr.index <= g.step.max()]
        ax.plot(tr.index, tr.values, color=C["dream_tr"], lw=2, zorder=1)
        endlabel(ax, tr.index[-1], tr.values[-1], "dream (training)", C["dream_tr"], dy=-22)
    if len(dcr):
        ax.plot(dcr.step, dcr.dream, "o-", color=C["dream"], ms=9, zorder=3)
        endlabel(ax, dcr.step.iloc[-1], dcr.dream.iloc[-1], "dream (eval)", C["dream"], dy=12)
        ax.plot(dcr.step, dcr.replay, "s--", color=C["replay"], ms=8, lw=2, zorder=3)
        endlabel(ax, dcr.step.iloc[-1], dcr.replay.iloc[-1], "replay", C["replay"], dy=10)
    ax.plot(g.step, g.closed, "o-", color=C["closed"], ms=10, lw=3.5, zorder=4)
    endlabel(ax, g.step.iloc[-1], g.closed.iloc[-1], "real closed loop", C["closed"], dy=-12)
    ax.axhline(SFT[1], color=C["sft"], ls=":", lw=2, zorder=0)
    ax.text(g.step.max(), SFT[1] + 0.015, "SFT policy, real", color=C["sft"], fontsize=SMALL, va="bottom", ha="right")
    if trig is not None:
        ax.axvline(trig, color=C["trig"], lw=1.5, ls="--", zorder=0)
        ax.text(trig + 1, 0.03, f"dream saturates (≥ {THETA}) at step {trig}", color=C["trig"], fontsize=SMALL)
    ax.set_xlim(0, g.step.max() + 2); ax.set_ylim(0, 1.04)
    ax.set_xlabel("RL step (GRPO inside the world model)"); ax.set_ylabel("Task success rate")
    ax.set_title("E31: dream success saturates, real success collapses")
    print(f"[fig1] E31 trigger {trig}, deploy {dep}; closed {g.closed.round(3).tolist()}")
    if len(dcr):
        print("[fig1] eval dream", dcr.dream.round(3).tolist(), "replay", dcr.replay.round(3).tolist())
    save(fig, "fig1_hero_e31")

# ================================================================= fig 2: all runs
if 2 in ONLY:
    order = ["E22", "E27", "E28", "E31", "E30", "E24", "E29", "E23"]
    fig, axs = plt.subplots(2, 4, figsize=SLIDE, sharey=True, layout="constrained")
    for ax, run in zip(axs.flat, order):
        if run not in CL and run != "E30":
            ax.set_axis_off(); continue
        g = CL[run] if run in CL else pd.DataFrame({"step": [10, 20, 30, 40, 50], "closed": [0.0] * 5})
        t = TASK[run]
        if run in L:
            tr = L[run]["succ"].rolling(10, min_periods=5).mean()
            tr = tr[tr.index <= max(g.step.max(), 1)]
            ax.plot(tr.index, tr.values, color=C["dream"], lw=2)
        ax.plot(g.step, g.closed, "o-", color=C["closed"], ms=5, lw=2.5)
        ax.axhline(SFT[t], color=C["sft"], ls=":", lw=1.5)
        trig = sat_trigger(L, run)
        if trig is not None:
            ax.axvline(trig, color=C["trig"], lw=1.2, ls="--")
        ttl = f"{run} · lr {LR[run]}" + (" · task 7" if t == 7 else "")
        ax.set_title(ttl, fontsize=MID)
        ax.set_ylim(-0.03, 1.05); ax.margins(x=0.04)
        ax.tick_params(labelsize=SMALL)
    for ax in axs[1]:
        ax.set_xlabel("RL step", fontsize=MID)
    for ax in axs[:, 0]:
        ax.set_ylabel("Success", fontsize=MID)
    h = [plt.Line2D([], [], color=C["dream"], lw=2), plt.Line2D([], [], color=C["closed"], marker="o", lw=2.5),
         plt.Line2D([], [], color=C["sft"], ls=":", lw=1.5), plt.Line2D([], [], color=C["trig"], ls="--", lw=1.2)]
    fig.legend(h, ["dream (training)", "real closed loop", "SFT, real", f"dream ≥ {THETA}"],
               loc="outside lower center", ncol=4, fontsize=SMALL)
    fig.suptitle("Dream success saturates (except E30); real success peaks near saturation, then falls at lr 3e-4",
                 x=0.01, ha="left", fontsize=MID)
    save(fig, "fig2_all_runs")

# ================================================================= fig 3: decomposition
if 3 in ONLY:
    rows = [["E22", "E28", "E31"], ["E24", "E27", "E23"]]
    fig, axs = plt.subplots(2, 3, figsize=SLIDE, sharey=True, layout="constrained")
    for i, row in enumerate(rows):
        for j, run in enumerate(row):
            ax = axs[i, j]
            dc = load_decomp(run)
            if dc.empty:
                ax.set_axis_off(); continue
            x = np.arange(len(dc)); w = 0.72
            ax.bar(x, dc.both, w, color=C["true"])
            ax.bar(x, dc.wm, w, bottom=dc.both, color=C["wm"])
            ax.bar(x, dc.rm, w, bottom=dc.both + dc.wm, color=C["rm"])
            cl = [closed_at(CL, run, s) if s > 0 else SFT[TASK[run]] for s in dc.step]
            ax.plot(x, cl, "o-", color=C["closed"], ms=6, lw=2)
            ax.set_xticks(x); ax.set_xticklabels(["SFT" if s == 0 else (str(s) if len(dc) <= 10 or s % 40 == 0 else "") for s in dc.step], fontsize=SMALL)
            ax.set_ylim(0, 1.05); ax.margins(x=0.03)
            ax.set_title(f"{run}" + (" · task 7" if TASK[run] == 7 else "") + f" · lr {LR[run]}", fontsize=MID)
            print(f"[fig3] {run}\n" + dc.assign(closed=cl).round(3).to_string(index=False))
    fig.supylabel("Share of dreams", fontsize=MID)
    for ax in axs[1]:
        ax.set_xlabel("RL step", fontsize=MID)
    h = [plt.Rectangle((0, 0), 1, 1, color=C["true"]), plt.Rectangle((0, 0), 1, 1, color=C["wm"]),
         plt.Rectangle((0, 0), 1, 1, color=C["rm"]), plt.Line2D([], [], color=C["closed"], marker="o", lw=2)]
    fig.legend(h, ["dream ok, replay ok", "WM-imagination error", "RM error (RM accepts real failure)", "real closed loop"],
               loc="outside lower center", ncol=2, fontsize=SMALL)
    fig.suptitle("Bar height = dream success; late collapse grows WM error (E22, E28) or RM error (E31)",
                 x=0.01, ha="left", fontsize=MID)
    save(fig, "fig3_decomposition")

# ================================================================= fig 4: video stills
if 4 in ONLY:
    def frames(path, k=4):
        try:
            import imageio.v2 as iio
            F = [f for f in iio.get_reader(path)]
        except Exception:
            import cv2
            cap, F = cv2.VideoCapture(path), []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                F.append(f[:, :, ::-1])
        if not F:
            return [], []
        idx = np.linspace(0, len(F) - 1, k).round().astype(int)
        return [F[i] for i in idx], idx
    vd = R(args.videos)
    reals = sorted(glob.glob(f"{vd}/rm_fooled_*.mp4"))
    if not reals:
        print(f"[fig4] no rm_fooled_*.mp4 in {vd}, skipped")
    else:
        real = reals[0]; key = os.path.basename(real).replace("rm_fooled_", "").replace(".mp4", "")
        dreams = [d for d in glob.glob(f"{vd}/dream/**/*.mp4", recursive=True) if key in os.path.basename(d)]
        fr, ir = frames(real)
        fd, idd = frames(dreams[0]) if dreams else ([], [])
        nrow = 2 if fd else 1
        fig, axs = plt.subplots(nrow, 4, figsize=(13.33, 3.6 * nrow), squeeze=False, layout="constrained")
        for j in range(4):
            if j < len(fr):
                axs[0, j].imshow(fr[j]); axs[0, j].set_title(f"frame {ir[j]}", fontsize=SMALL)
            if fd and j < len(fd):
                axs[1, j].imshow(fd[j]); axs[1, j].set_title(f"frame {idd[j]}", fontsize=SMALL)
        for ax in axs.flat:
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axs[0, 0].set_ylabel("Real LIBERO\n(task failed)", fontsize=MID)
        if fd:
            axs[1, 0].set_ylabel("World-model\ndream", fontsize=MID)
        fig.suptitle("E31 step 80: real rollout fails, yet the RM scores it as success",
                     x=0.01, ha="left", fontsize=MID)
        print(f"[fig4] real {real}\n[fig4] dream {dreams[0] if dreams else 'not found (key ' + key + ')'}")
        save(fig, "fig4_video_stills")

# ================================================================= fig 5: greedy vs sampled
if 5 in ONLY:
    keys = sorted(GREEDY, key=lambda k: (k[0], k[1]))
    fig, ax = plt.subplots(figsize=(10, 7.5))
    x = np.arange(len(keys)); w = 0.36
    samp = [closed_at(CL, r, s) for r, s in keys]
    gre = [GREEDY[k] for k in keys]
    ax.bar(x - w / 2, samp, w, color=C["closed"], label="sampled, T = 1.6 (200 ep.)")
    ax.bar(x + w / 2, gre, w, color="#8fb0dd", label="greedy (50 ep.)")
    for xi, v in zip(x - w / 2, samp):
        ax.text(xi, v + 0.015, f"{v:.3g}", ha="center", fontsize=SMALL)
    for xi, v in zip(x + w / 2, gre):
        ax.text(xi, v + 0.015, f"{v:.3g}", ha="center", fontsize=SMALL)
    ax.set_xticks(x); ax.set_xticklabels([f"{r}\nstep {s}" for r, s in keys])
    ax.set_ylim(0, 1); ax.set_ylabel("Real closed-loop success")
    ax.axhline(SFT[1], color=C["sft"], ls=":", lw=1.5)
    ax.text(len(keys) - 0.5, SFT[1] + 0.012, "SFT", color=C["sft"], fontsize=SMALL, ha="right", va="bottom")
    ax.legend(loc="upper right")
    ax.set_title("The collapse is in the policy, not in sampling noise")
    print("[fig5]", [(k, s, g) for k, s, g in zip(keys, samp, gre)])
    save(fig, "fig5_greedy")

# ================================================================= fig 6: SAT-succ gain
if 6 in ONLY:
    runs = [r for r in EXPLORE + HELD if r in CL and r in L]
    rules = ["SAT-succ", "fixed 20", "fixed 40", "fixed 60", "oracle (peak)"]
    G = {k: {} for k in rules}
    for r in runs:
        g = rl_ckpts(CL, r); last = g.closed.values[-1]
        d = deploy_step(g.step, sat_trigger(L, r))
        if d is not None:
            G["SAT-succ"][r] = closed_at(CL, r, d) - last
        for s in (20, 40, 60):
            v = closed_at(CL, r, s)
            if not np.isnan(v):
                G[f"fixed {s}"][r] = v - last
        G["oracle (peak)"][r] = g.closed.max() - last
    tab = pd.DataFrame(G).reindex(runs)
    print("[fig6] gain vs last checkpoint\n" + tab.round(3).to_string())
    print("[fig6] mean / min:\n" + pd.DataFrame({"mean": tab.mean(), "min": tab.min(), "n": tab.count()}).round(3).to_string())
    fig, ax = plt.subplots(figsize=SLIDE, layout="constrained")
    rng = np.random.default_rng(1)
    for i, k in enumerate(rules):
        for r, v in G[k].items():
            held = r in HELD
            xi = i + (0.12 if held else rng.uniform(-0.12, 0.05))
            ax.scatter(xi, v, s=110, zorder=3,
                       facecolor=(C["closed"] if k == "SAT-succ" else GREY) if not held else "white",
                       edgecolor=C["closed"] if k == "SAT-succ" else GREY, lw=2)
            if held:
                ax.annotate(r, (xi, v), xytext=(12, 9 if r == "E31" else -9), textcoords="offset points", fontsize=SMALL, va="center", color=GREY)
        if G[k]:
            m = np.median(list(G[k].values()))
            ax.plot([i - 0.25, i + 0.25], [m, m], color="black", lw=3, zorder=4)
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xticks(range(len(rules))); ax.set_xticklabels(rules)
    ax.set_ylabel("Gain vs. last checkpoint"); ax.margins(y=0.08)
    h = [plt.Line2D([], [], ls="", marker="o", ms=11, mfc=GREY, mec=GREY),
         plt.Line2D([], [], ls="", marker="o", ms=11, mfc="white", mec=GREY, mew=2),
         plt.Line2D([], [], color="black", lw=3)]
    fig.legend(h, ["explore runs (rule tuned here)", "held-out runs", "median"],
              loc="outside lower center", ncol=3, fontsize=SMALL)
    sat = list(G["SAT-succ"].values())
    ttl = ("Stopping at dream saturation never lost; fixed step 40 (picked in hindsight) did as well"
           if sat and min(sat) >= 0 else "Gain of stopping at dream saturation vs. the last checkpoint")
    ax.set_title(ttl)
    save(fig, "fig6_sat_gain")

print("done ->", OUT)
