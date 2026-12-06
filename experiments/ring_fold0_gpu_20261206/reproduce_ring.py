"""Portable fresh rerun from the immutable original ZIP, never over old results."""
import argparse, hashlib, os
from pathlib import Path
import subprocess, sys, zipfile

p=argparse.ArgumentParser();p.add_argument('--input-zip',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
expected='2ad1680cd20d2097b05ec1500e6078d2c3cc08807e2414ac960761483fe0ac52'
assert hashlib.file_digest(a.input_zip.open('rb'),'sha256').hexdigest()==expected
assert not a.out.exists(),'Choose a new output directory to preserve existing runs'
out=a.out.resolve();out.mkdir(parents=True)
with zipfile.ZipFile(a.input_zip) as z:
    for item in z.infolist():assert (out/item.filename).resolve().is_relative_to(out)
    assert z.testzip() is None
    z.extractall(out)
env=os.environ.copy();env.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6')
for script in ['run_gpu.py','time_ring.py']:
    with (out/(script+'.log')).open('x',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-u',script],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
print('COMPLETE',out)
