"""Audit frozen inputs without changing source, initial model, or protocol."""
from pathlib import Path
import csv, hashlib, json, collections, subprocess, sys
import numpy as np
from PIL import Image
import torch

BASE=Path(__file__).resolve().parent
STUDY=BASE/'ring_fold0_20261206'
roots=list((STUDY/'input').rglob('run_gpu.py'));assert len(roots)==1,roots
root=roots[0].parent
audit=STUDY/'audit';audit.mkdir(exist_ok=True)
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rows=read(root/'Ring_fold0.csv');initial=read(root/'fold0_initial/initial.csv')
assert len(rows)==len(initial)==600
assert [r['img_path'] for r in rows]==[r['img_path'] for r in initial]
for a,b in zip(rows,initial):
    assert all(a[k]==b[k] for k in a),a['img_path']
assert len({r['img_path'] for r in rows})==600
splits={s:[r for r in rows if r['split']==s] for s in ['fit','val','held']}
objects={s:{r['object_name'] for r in rr} for s,rr in splits.items()}
assert [len(splits[s]) for s in splits]==[320,80,200]
assert [len(objects[s]) for s in objects]==[32,8,20]
assert not any(objects[a]&objects[b] for a,b in [('fit','val'),('fit','held'),('val','held')])
files={};pixels={};duplicates=[];data=[]
for r in rows:
    p=(root/'data'/r['img_path']).resolve();assert p.is_relative_to((root/'data').resolve())
    assert p.is_file()
    digest=sha(p)
    with Image.open(p) as im:
        rgb=im.convert('RGB');dimensions=im.size
        pix=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
    for table,key,kind in [(files,digest,'bytes'),(pixels,pix,'pixels')]:
        if key in table and table[key]['split']!=r['split']:
            duplicates.append({'kind':kind,'a':table[key]['img_path'],'b':r['img_path']})
        table[key]=r
    data.append({'img_path':r['img_path'],'split':r['split'],'object_name':r['object_name'],'sha256':digest,'pixel_sha256':pix,'dimensions':dimensions})
assert not duplicates,duplicates
masks=sorted({r['mask_path'] for r in rows if r['mask_path']})
assert len(masks)==29
for m in masks:assert (root/'data'/m).is_file()
weights=root/'weights/resnet18-f37072fd.pth'
assert sha(weights)=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
held=[r for r in initial if r['split']=='held']
summary=json.loads((root/'fold0_initial/summary.json').read_text())
assert summary['threshold']==0.4166110157966614
assert sum(r['initial_alarm']=='1' and r['image_anomaly']=='0' for r in held)==49
miss=[r for r in held if r['initial_alarm']=='0' and r['image_anomaly']=='1']
assert len(miss)==10 and sum(r['review']=='1' for r in held)==40
assert sum(r['review']=='1' for r in miss)==2
sys.path.insert(0,str(root))
from runtime_models import select_review
records=[{'path':r['img_path'],'initial_alarm':int(r['initial_alarm']),'initial_score':float(r['initial_score']),'center_brightness':float(r['center_brightness'])} for r in held]
assert select_review(records)=={r['img_path'] for r in held if r['review']=='1'}
frozen={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and 'data' not in p.relative_to(root).parts and p.suffix not in ['.pyc']}
source=BASE/'github_handoff/LightShift-AD-ring-input/experiments/ring_review_fold0'
matches={}
for p in root.glob('*.py'):
    other=source/p.name
    matches[p.name]={'sha256':sha(p),'git_sha256':sha(other) if other.exists() else None,'normalized_equal':other.exists() and p.read_text(encoding='utf-8-sig')==other.read_text(encoding='utf-8-sig')}
assert all(v['normalized_equal'] for v in matches.values()),matches
assert not (root/'fold0_local').exists(), 'Fresh output required; do not silently resume checkpoint'
result={'root':str(root),'objects_disjoint':True,'cross_split_byte_or_pixel_duplicates':duplicates,'counts':{s:{'images':len(rr),'objects':len(objects[s]),'labels':dict(collections.Counter(r['image_anomaly'] for r in rr))} for s,rr in splits.items()},'masks':len(masks),'frozen_initial':summary,'selected_missed_defects':[r['img_path'] for r in miss if r['review']=='1'],'unselected_misses':8,'source_matches':matches,'cuda':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'python':sys.version}
(audit/'preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(audit/'data_hashes.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
(audit/'frozen_files_sha256.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
(audit/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='source_matches'},ensure_ascii=False,indent=2),flush=True)
