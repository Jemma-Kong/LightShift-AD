import csv, io, json, sys, zipfile
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18
from torchvision.transforms.functional import pil_to_tensor

out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root))
from detector_run import detector
from run_crops import encode

def read_csv(name):
    with (out/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def windows(boxes,w,h,limit):
    if not boxes:return []
    x,y,X,Y=boxes[0]
    side=min(w,h,max(64,round(2*max(X-x,Y-y))))
    picked=[]
    for x,y,X,Y in boxes:
        left=min(max(round((x+X-side)/2),0),w-side)
        top=min(max(round((y+Y-side)/2),0),h-side)
        overlaps=False
        for a,b,_,_ in picked:
            inter=max(0,side-abs(left-a))*max(0,side-abs(top-b))
            if inter/(2*side**2-inter)>.25:
                overlaps=True
                break
        if not overlaps:
            picked.append((left,top,left+side,top+side))
        if len(picked)==limit:break
    return picked

torch.set_num_threads(4)
net=resnet18()
net.load_state_dict(torch.load(root/'weights/resnet18-f37072fd.pth',weights_only=True))
net.fc=torch.nn.Identity()
net.eval()
base=read_csv('matched_per_image.csv')
prev=read_csv('threefold_candidates.csv')
scores={(int(r['fold']),r['path'],r['method']):float(r['score']) for r in prev}
details=[]
timings=[]
report=[]
for fold in range(3):
    key=f'fold{fold}'
    with zipfile.ZipFile(sys.argv[1] if fold==0 else out/'ring_threefold_gpu_20261207_handoff.zip') as z:
        def member(s):
            return z.read(next(n for n in z.namelist() if n.endswith('/'+s)))
        det=detector().eval()
        det.load_state_dict(torch.load(io.BytesIO(member(key+'_local/detector.pt')),map_location='cpu',weights_only=True))
        head=np.load(io.BytesIO(member(key+'_local/crop_head.npz')))
        coef,intercept=head['coef'],head['intercept']
    def run(path,k):
        start=perf_counter()
        with Image.open(root/'data'/path) as src: im=src.convert('RGB')
        with torch.inference_mode():
            boxes=det([pil_to_tensor(im).float()/255])[0]['boxes'].tolist()
        after_det=perf_counter()
        cuts=windows(boxes,*im.size,k)
        if cuts:
            feats=encode(net,[im.resize((96,96),Image.Resampling.BILINEAR,box=b) for b in cuts],'cpu')
            score=float((1/(1+np.exp(-(feats@coef.T+intercept)))).max())
        else:score=0.
        end=perf_counter()
        return dict(score=score,ms=(end-start)*1000,crop_ms=(end-after_det)*1000,boxes=len(cuts))
    val=[r for r in base if int(r['fold'])==fold and r['split']=='val_normal']
    run(val[0]['path'],1);run(val[0]['path'],3)
    threshold={1:0.,3:0.}
    for i,r in enumerate(val):
        for k in ([1,3] if i%2==0 else [3,1]):
            measured=run(r['path'],k)
            timings.append(dict(fold=fold,path=r['path'],k=k,**measured))
            threshold[k]=max(threshold[k],measured['score'])
    held=[r for r in base if int(r['fold'])==fold and r['split']=='held']
    assert len(val)==40 and len(held)==200
    changes=[]
    for r in held:
        decisions={k:int(int(r['initial']) or scores.get((fold,r['path'],f'det{k}'),0.)>threshold[k]) for k in (1,3)}
        changes.append(dict(fold=fold,path=r['path'],object=r['object'],truth=int(r['truth']),one=decisions[1],three=decisions[3]))
    details.extend(changes)
    stats={arm:[sum(r[arm]>r['truth'] for r in changes),sum(r[arm]<r['truth'] for r in changes)] for arm in ('one','three')}
    report.append(dict(fold=fold,threshold=threshold,stats=stats))
    print(report[-1],flush=True)
for file,rows in [('final_predictions.csv',details),('final_cpu_timing.csv',timings)]:
    with (out/file).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
means={k:{field:np.mean([r[field] for r in timings if r['k']==k]) for field in ('ms','crop_ms','boxes')} for k in (1,3)}
(out/'final_calibration.json').write_text(json.dumps(dict(folds=report,mean_cpu=means),indent=2))
print(means)
