"""Phase 2 pre-encode on Kaggle interactive T4 (NO background commit).

Streams BridgeData V2 strided shards from public GCS HTTPS, encodes
frozen Qwen vision+text latents, deletes each shard. Resumable:
per-shard parts in data/cache/bridge/parts survive session restarts
if /kaggle/working persists. Weights: expects Qwen3.5-0.8B in
weights/ (upload as private dataset, 1.7GB) or set QWEN_WEIGHTS env.
First run a 2-shard smoke:  python kaggle/phase2_preencode.py --smoke
then full:                 python kaggle/phase2_preencode.py
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    smoke = "--smoke" in sys.argv
    weights = os.environ.get("QWEN_WEIGHTS",
                             os.path.join(ROOT, "weights/Qwen3.5-0.8B"))
    assert os.path.isdir(weights), f"weights missing: {weights}"
    cmd = [sys.executable, os.path.join(ROOT, "pipeline/preencode_bridge.py"),
           "--weights", weights, "--device", "cuda",
           "--target-labeled", "8192"]
    if smoke:
        cmd += ["--max-shards", "2", "--target-labeled", "64",
                "--out", os.path.join(ROOT, "data/cache/bridge_smoke")]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    print("PHASE2_PREENCODE_DONE smoke=" + str(smoke), flush=True)


if __name__ == "__main__":
    main()
