"""Beat 7 on RL: does a second world model (OpenSora) catch the false successes RL creates?

For each RL checkpoint with OpenSora re-dreams (results/wm_replay/opensora_rl/<tag>/stepNNN),
joined with that checkpoint's replay labels and closed-loop log:
  dream      = Wan dream success of the policy's own dreams
  confirmed  = Wan dream success AND OpenSora also succeeds on the same actions
  replay     = the same actions executed in LIBERO;  closed = policy closed loop in LIBERO
  kept(true/false) = share of true / false dream successes that OpenSora also calls successes
A useful stop signal is one whose curve tracks the real curves (peak, then fall) while dream stays high.
Step 0 (SFT) uses the D8 data: wm_replay/opensora_s202/taskTT + bon_formal/taskTT/replay.jsonl.

python a07_detector_rl.py --tag rl_t01_lr3e-4 --task 1
"""
import argparse, glob, json, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--task", type=int, required=True)
a = ap.parse_args()
R = os.environ["PROJ"] + "/results"


def closed_rate(log):
    if not os.path.exists(log):
        return float("nan"), 0
    v = [m == "True" for m in re.findall(r"task_id=\d+, trial_id=\d+, success=(True|False)", open(log).read())]
    return (np.mean(v) if v else float("nan")), len(v)


rows = [(0, f"{R}/wm_replay/opensora_s202/task{a.task:02d}", f"{R}/bon_formal/task{a.task:02d}")]
for d in sorted(glob.glob(f"{R}/wm_replay/opensora_rl/{a.tag}/step*")):
    s = int(re.search(r"step(\d+)", d)[1])
    rows.append((s, d, f"{R}/rl_eval/{a.tag}/step{s:03d}/dream"))

print(f"{a.tag}, task {a.task}")
print("step    n  dream  confirmed  replay  closed | OpenSora kept: true  false | precision of dream success: raw -> confirmed")
for s, osd, src in rows:
    rp = f"{src}/replay.jsonl"
    if not os.path.exists(rp):
        continue
    rep = {json.loads(l)["file"]: json.loads(l)["replay_success"] for l in open(rp)}
    D, O, Rr = [], [], []
    for f in glob.glob(f"{osd}/i*_k*.npz"):
        n = os.path.basename(f)
        if n not in rep:
            continue
        z = np.load(f)
        D.append(bool(z["src_dream_success"])); O.append(bool(z["dream_success"])); Rr.append(bool(rep[n]))
    if not D:
        continue
    D, O, Rr = map(np.array, (D, O, Rr))
    cl, ncl = closed_rate(f"{R}/rl_eval/{a.tag}/step{s:03d}/closed.log")
    ts, fs = D & Rr, D & ~Rr
    kt = O[ts].mean() if ts.any() else float("nan")
    kf = O[fs].mean() if fs.any() else float("nan")
    prec_raw = Rr[D].mean() if D.any() else float("nan")
    prec_conf = Rr[D & O].mean() if (D & O).any() else float("nan")
    print(f"{s:4d} {len(D):4d}  {D.mean():.3f}  {(D & O).mean():.3f}      {Rr.mean():.3f}   {cl:.3f} |"
          f"   {kt:.2f} ({ts.sum():3d})  {kf:.2f} ({fs.sum():3d}) |   {prec_raw:.3f} -> {prec_conf:.3f}")
