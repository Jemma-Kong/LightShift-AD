import argparse,csv,hashlib,shutil,subprocess,sys
from pathlib import Path
import torch
parser=argparse.ArgumentParser()
parser.add_argument("--base",type=Path,required=True,help="Extracted original Ring input folder")
parser.add_argument("--prepare-only",action="store_true")
args=parser.parse_args()
base=args.base.resolve()
if not args.prepare_only and not torch.cuda.is_available():raise SystemExit("CUDA GPU required")
for fold in (1,2):
    d=Path(__file__).resolve().parent/f"fold{fold}"
    rows=list(csv.DictReader((d/f"Ring_fold{fold}.csv").open(encoding="utf-8-sig")))
    assert len(rows)==600
    paths={Path("data")/r[k] for r in rows for k in ("img_path","mask_path") if r[k]}
    weight=Path("weights/resnet18-f37072fd.pth")
    assert hashlib.sha256((base/weight).read_bytes()).hexdigest()=="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    for rel in sorted(paths|{weight}):
        dest=d/rel
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            try:dest.hardlink_to(base/rel)
            except OSError:shutil.copyfile(base/rel,dest)
    if args.prepare_only:continue
    for script,marker in [("ring_initial.py","initial/summary.json"),("ring_local.py","local/summary.json"),("time_ring.py","timing/comparison.json")]:
        if not (d/f"fold{fold}_{marker}").exists():
            subprocess.run([sys.executable,"-u",script],cwd=d,check=True)
