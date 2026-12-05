
from pathlib import Path
import subprocess
import sys

root = Path("data_root.txt").read_text(
    encoding="utf-8"
).strip()

command = [
    sys.executable,
    "baselines/patchcore/baseline.py",
    "--root", root,
    "--category", "can",
    "--out", "results/member4/B0_can",
    "--device", "cpu"
]

subprocess.run(command, check=True)
