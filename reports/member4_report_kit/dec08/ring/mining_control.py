import csv, io, json, random, sys, zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torchvision.models import resnet18
from torchvision.transforms.functional import pil_to_tensor

out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root))
from detector_run import detector
from ring_local import boxes
from run_crops import pair, encode

def source(archive,suffix):
    names=[n for n in archive.namelist() if n.endswith('/'+suffix)]
    assert len(names)==1
    return archive.read(names[0])

torch.set_num_threads(4)
net=resnet18()
net.load_state_dict(torch.load(root/'weights/resnet18-f37072fd.pth',weights_only=True))
net.fc=torch.nn.Identity()
net.eval()
def image(row):
    with Image.open(root/'data'/row['img_path']) as im:
        return im.convert('RGB')
def proposals(im,det):
    with torch.inference_mode():
        return det([pil_to_tensor(im).float()/255])[0]['boxes'][:5].tolist()
def feature(im,box):
    return encode(net,[pair(im,box)[1]],'cpu')[0]

summary=[]
for fold in range(3):
    key=f'fold{fold}'
    with zipfile.ZipFile(sys.argv[1] if fold==0 else out/'ring_threefold_gpu_20261207_handoff.zip') as z:
        rows=list(csv.DictReader(io.StringIO(source(z,key+'_initial/initial.csv').decode('utf-8-sig'))))
        det=detector().eval()
        det.load_state_dict(torch.load(io.BytesIO(source(z,key+'_local/detector.pt')),map_location='cpu',weights_only=True))
        old=np.load(io.BytesIO(source(z,key+'_local/crop_head.npz')))
        pred=json.loads(source(z,key+'_timing/B1/predictions.json'))
    meta={r['img_path']:r for r in rows}
    train=[r for r in rows if r['split']=='fit']
    normals=[r for r in train if r['image_anomaly']=='0']
    rng=random.Random(42)
    X=[];y=[]
    for r in train:
        if r['image_anomaly']!='1' or r['detectable'].lower()=='false':
            continue
        for b in boxes(r):
            normal=rng.choice([v for v in normals if v['illumination']==r['illumination']])
            for item,label in [(r,1),(normal,0)]:
                X.extend(encode(net,pair(image(item),b),'cpu'));y.extend([label,label])
    extra={'random':[],'hard':[]}
    mining=[]
    # One training normal per object and light; both arms see exactly the same images.
    for r in normals:
        im=image(r)
        b=proposals(im,det)
        if not b: continue
        features=encode(net,[pair(im,box)[1] for box in b],'cpu')
        logits=(features@old['coef'].T+old['intercept']).ravel()
        j=rng.randrange(len(b)); k=int(logits.argmax())
        extra['random'].append(features[j]);extra['hard'].append(features[k])
        mining.append([float(logits[j]),float(logits[k])])
    heads={name:LogisticRegression(C=1,max_iter=2000,random_state=42).fit(np.vstack([X,ex]),y+[0]*len(ex)) for name,ex in extra.items()}
    vals={name:[] for name in heads}
    for r in rows:
        if r['split']!='val' or r['image_anomaly']!='0':continue
        im=image(r);b=proposals(im,det)
        feat=feature(im,b[0])[None] if b else None
        for name,head in heads.items():
            vals[name].append(head.decision_function(feat).item() if b else -1e6)
    thresholds={name:max(v) for name,v in vals.items()}
    records=[]
    for r in pred:
        path=r['path']; m=meta[path];record=dict(path=path,truth=int(m['image_anomaly']),object=m['object_name'])
        feat=feature(image(m),r['candidate'])[None] if r['review'] and r['candidate'] else None
        for name,head in heads.items():
            score=head.decision_function(feat).item() if feat is not None else -1e6
            record[name]=int(r['initial_alarm'] or score>thresholds[name])
        records.append(record)
    with (out/f'mining_fold{fold}.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,records[0]);writer.writeheader();writer.writerows(records)
    report=dict(fold=fold,mined=len(mining),mean_training_logits=np.mean(mining,axis=0).tolist(),thresholds=thresholds,
                results={name:[sum(r[name]>r['truth'] for r in records),sum(r[name]<r['truth'] for r in records)] for name in heads})
    summary.append(report);print(report,flush=True)
    (out/'mining_summary.json').write_text(json.dumps(summary,indent=2))
