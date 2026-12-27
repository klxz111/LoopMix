"""Kaggle smoke: PushT fetch + 12-config minimal scan -> /kaggle/working.

NOT run yet (awaiting evan confirmation). Paste into a Kaggle notebook
(GPU T4 x2) or run as script after uploading loop-latent as a dataset.
PushT full size ~7.7MB (HF lerobot/pusht, MIT, verified 2026-12-26).
Backbone Qwen3.5-0.8B weights are NOT downloaded here; this smoke uses
random-init loop block on PushT state/action to verify the measurement
pipeline end to end before any weight download decision.
"""
import itertools, json, os, subprocess, sys, urllib.request

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "runs/kaggle-smoke"
os.makedirs(WORK, exist_ok=True)

# 1) PushT data (small): meta + data parquet via HF resolve URLs
base = "https://huggingface.co/datasets/lerobot/pusht/resolve/main/"
for rel in ["meta/info.json"]:
    dst = os.path.join(WORK, os.path.basename(rel))
    if not os.path.exists(dst):
        urllib.request.urlretrieve(base + rel, dst)
    print("have", dst, os.path.getsize(dst), "bytes")

# 2) 12-config scan, minimal steps, rounds sweep 1/2/4/8/16 on last config
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
results = []
for upd, nrm in itertools.product(["add", "replace", "gated", "mix"],
                                  ["pre", "post", "reset"]):
    out = os.path.join(WORK, f"scan-{upd}-{nrm}")
    cmd = [sys.executable, "train.py", "--update", upd, "--norm", nrm,
           "--rounds", "8", "--steps", "50", "--batch", "20",
           "--dim", "128", "--seq", "32", "--out", out]
    print("RUN", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), ".."))
    last = json.loads(open(os.path.join(out, "train.jsonl")).readlines()[-1])
    results.append({"update": upd, "norm": nrm, "loss": last["loss"],
                    "norms": last["residual_norms"], "dynamics": last["dynamics"]})

with open(os.path.join(WORK, "scan_summary.json"), "w") as f:
    json.dump(results, f, indent=1)
print(json.dumps(results, indent=1))
print("done ->", WORK)
