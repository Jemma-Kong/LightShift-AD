"""Supplemental same-session timing only; leave historical fold0 immutable."""
from pathlib import Path
import csv,hashlib,json,os,shutil,subprocess,sys
import torch

BASE=Path(__file__).resolve().parent;S=BASE/'ring_remaining_20261207';OLD=BASE/'ring_fold0_20261206/input'
ROOT=S/'same_session/fold0';assert not ROOT.exists();ROOT.mkdir(parents=True)
def link(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    try:target.hardlink_to(source)
    except OSError:shutil.copy2(source,target)
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
for p in OLD.glob('*.py'):shutil.copy2(p,ROOT/p.name)
shutil.copy2(OLD/'Ring_fold0.csv',ROOT/'Ring_fold0.csv')
for folder in ['fold0_initial','fold0_local']:
    for p in (OLD/folder).rglob('*'):
        if p.is_file():link(p,ROOT/folder/p.relative_to(OLD/folder))
with (OLD/'fold0_local/paired_200.csv').open() as f:rows=list(csv.DictReader(f))
for row in rows:link(OLD/'data'/row['img_path'],ROOT/'data'/row['img_path'])
link(OLD/'weights/resnet18-f37072fd.pth',ROOT/'weights/resnet18-f37072fd.pth')
before={str(p.relative_to(OLD)).replace('\\','/'):sha(p) for folder in ['fold0_initial','fold0_local','fold0_timing'] for p in (OLD/folder).rglob('*') if p.is_file()}
env=os.environ.copy();env.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',PYTHONUTF8='1')
subprocess.run([sys.executable,'-u',str(BASE/'ring_remaining_stage.py'),'--root',str(ROOT),'--stage','time_ring.py'],cwd=ROOT,env=env,check=True)
historical=torch.load(OLD/'fold0_timing/classifier.pt',map_location='cpu',weights_only=True)
today=torch.load(ROOT/'fold0_timing/classifier.pt',map_location='cpu',weights_only=True)
assert historical['threshold']==today['threshold']
assert all(torch.equal(v,today['state_dict'][k]) for k,v in historical['state_dict'].items())
assert all(sha(OLD/name)==digest for name,digest in before.items())
result={'reason':'New fold timings differ materially from historical prior-day fold0 timing. Added a separate same-session frozen-weight benchmark to distinguish session cost from model/fold changes; never substitute or overwrite history.','weights_and_initial_threshold_identical':True,'historical_outputs_unchanged':True,'no_training_performed':True,'root':str(ROOT),'old_output_hashes':before,'new_comparison':json.loads((ROOT/'fold0_timing/comparison.json').read_text())}
(S/'audit/same_session_fold0.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('FROZEN_FOLD0_SAME_SESSION_RETIME_COMPLETE',flush=True)
