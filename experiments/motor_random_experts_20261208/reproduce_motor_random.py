"""Portable rerun of the supplied control with fixed cache/global warm start."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
assert not a.out.exists(),'Use a new output directory'
assets=json.loads((root/'required_asset_hashes.json').read_text(encoding='utf-8'))
for name,digest in assets.items():
    file=root/name;assert file.is_file(),f'Full package required, missing {name}'
    assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==digest,name
env=os.environ.copy();env.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',PYTHONUTF8='1')
subprocess.run([sys.executable,'-u',str(root/'packet/run_control.py'),'--study',str(root/'study'),'--out',str(a.out.resolve())],cwd=root,env=env,check=True)
print('ALL3_RANDOM_ROUTES_COMPLETE',a.out.resolve())
