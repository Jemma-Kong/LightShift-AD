"""Portable fresh two-fold rerun; originals and old results are never overwritten."""
import argparse,hashlib,os
from pathlib import Path
import subprocess,sys,zipfile

p=argparse.ArgumentParser();p.add_argument('--input-zip',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--scripts-zip',type=Path,default=Path(__file__).resolve().parent/'input/ring_folds1_2_gpu.zip');a=p.parse_args()
assert not a.out.exists(),'Use a new output directory'
expected={a.input_zip:'2ad1680cd20d2097b05ec1500e6078d2c3cc08807e2414ac960761483fe0ac52',a.scripts_zip:'be433c5a7b57cc75a516ae8de29b5652e259a945282e7eee7dc51c7e3b1709cf'}
for file,digest in expected.items():assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==digest,file
out=a.out.resolve();out.mkdir(parents=True)
for file,name in [(a.input_zip,'base'),(a.scripts_zip,'remaining')]:
    target=out/name;target.mkdir()
    with zipfile.ZipFile(file) as z:
        for entry in z.infolist():assert (target/entry.filename).resolve().is_relative_to(target)
        assert z.testzip() is None;z.extractall(target)
env=os.environ.copy();env.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',PYTHONUTF8='1')
with (out/'run_remaining.log').open('x',encoding='utf-8') as log:
    subprocess.run([sys.executable,'-u','run_remaining.py','--base',str(out/'base')],cwd=out/'remaining',env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
print('BOTH_FOLDS_COMPLETE',out)
