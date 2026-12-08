import glob, os, sys
import torch
from safetensors import safe_open
ck = sys.argv[1]
f = ck if ck.endswith(".pt") else os.path.join(ck, "actor/model_state_dict/full_weights.pt")
sft_dir = os.environ["PROJ"] + "/models/Openvla-oft-SFT-libero-object-traj1"
sd = torch.load(f, map_location="cpu")
base = {k: v for k, v in sd.items() if "lora_" not in k}
print(f"{len(sd)} tensors, {len(base)} non-LoRA")
where = {}
for shard in sorted(glob.glob(f"{sft_dir}/*.safetensors")):
    with safe_open(shard, "pt") as h:
        for k in h.keys(): where[k] = shard
def sft_name(k):
    k = k.replace("base_model.model.", "", 1).replace(".base_layer.", ".")
    for pre in ("", "_fsdp_wrapped_module.", "module."):
        if k.startswith(pre) and k[len(pre):] in where: return k[len(pre):]
    return None
missing, diffs, handles = [], [], {}
for k, v in base.items():
    n = sft_name(k)
    if n is None: missing.append(k); continue
    sh = where[n]
    if sh not in handles: handles[sh] = safe_open(sh, "pt")
    ref = handles[sh].get_tensor(n)
    if ref.shape != v.shape: diffs.append((k, float("inf"), f"shape {tuple(v.shape)} vs {tuple(ref.shape)}")); continue
    diffs.append((k, (v.float() - ref.float()).abs().max().item(), str(v.dtype)))
big = [x for x in diffs if x[1] > 1e-2]
print(f"compared {len(diffs)}, not found in SFT {len(missing)}, max |diff| {max(x[1] for x in diffs):.3g}, tensors with |diff| > 1e-2: {len(big)}")
for x in sorted(big, key=lambda x: -x[1])[:10]: print("  DIFF", x)
for k in missing[:10]: print("  NOT IN SFT", k)
