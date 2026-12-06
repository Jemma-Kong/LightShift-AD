"""Single entry point for the member-one GPU handoff."""
from pathlib import Path
import hashlib
import subprocess
import sys
import torch
root=Path(__file__).resolve().parent
def run(script):
    subprocess.run([sys.executable,"-u",script],cwd=root,check=True)
if __name__=="__main__":
    if not torch.cuda.is_available(): raise SystemExit("Select a CUDA GPU runtime before starting.")
    import csv
    rows=list(csv.DictReader((root/"Ring_fold0.csv").open(encoding="utf-8-sig")))
    if any(not (root/"data"/r[k]).is_file() for r in rows for k in ("img_path","mask_path") if r[k]):
        run("prepare_ring_fold0.py")
    w=root/"weights/resnet18-f37072fd.pth"
    if not w.is_file():
        w.parent.mkdir(exist_ok=True)
        torch.hub.download_url_to_file("https://download.pytorch.org/models/resnet18-f37072fd.pth",str(w),hash_prefix="f37072fd")
    if hashlib.sha256(w.read_bytes()).hexdigest()!="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":
        raise ValueError("ImageNet weight checksum mismatch")
    if not (root/"fold0_initial/summary.json").is_file():run("ring_initial.py")
    run("ring_local.py")
