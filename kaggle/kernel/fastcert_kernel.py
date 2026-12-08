"""Kaggle CPU kernel: full fast-certificate run on every required scenario.

One kernel so every method is timed on the same machine. Downloads the published partitions from
Hugging Face (internet must be enabled on the kernel), runs evaluate_fastcert.py, and leaves
results/fastcert_all.json in /kaggle/working for `kaggle kernels output`.
"""
import glob
import os
import subprocess
import sys

found = []
for root, dirs, files in os.walk("/kaggle/input"):
    if "certificate.py" in files and "certify.py" in files:
        found.append(root)
    if root.count(os.sep) > 6:
        dirs[:] = []
print("code dirs found:", found, flush=True)
if not found:
    print("input tree:", [os.path.join(r, f) for r, d, fs in os.walk("/kaggle/input") for f in fs][:40],
          flush=True)
    raise SystemExit("code dataset not mounted under /kaggle/input")
pkg = found[0]
sys.path.insert(0, pkg)
work = "/kaggle/working"
os.makedirs(work, exist_ok=True)

print("package:", pkg, flush=True)
print("working:", work, flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=False)

jobs = [(p, "test_1") for p in range(5)] + [(0, "test_20")]
for part, split in jobs:
    done = os.path.exists(os.path.join(work, "data", split, f"part{part}", "genco_predictions.parquet"))
    if done:
        print("already present:", split, part, flush=True)
        continue
    print("fetching", split, "part", part, flush=True)
    subprocess.run([sys.executable, os.path.join(pkg, "fetch.py"), str(part), split],
                   cwd=work, check=True)

env = dict(os.environ)
env["PYTHONPATH"] = pkg + os.pathsep + env.get("PYTHONPATH", "")
out = os.path.join(work, "results", "fastcert_all.json")
cmd = [sys.executable, os.path.join(pkg, "evaluate_fastcert.py"),
       "--out", out, "--two-step-if-low", "--natural-diagnostic", "--natural-max", "50"]
print("running", " ".join(cmd), flush=True)
subprocess.run(cmd, cwd=work, env=env, check=True)
print("wrote", out, os.path.getsize(out) if os.path.exists(out) else "MISSING", flush=True)
