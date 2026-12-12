"""Train Ring initial classifier and freeze fold-0 routing before local review."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import experiment as e
from models import DefectHead, trunk_forward, predict_head
from runtime_models import brightness, select_review

root=Path(__file__).resolve().parent
out=root/'fold2_initial'
device='cuda' if torch.cuda.is_available() else 'cpu'

def main():
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    e.DEVICE=device
    e.predict_head=lambda model, features, ids: predict_head(model,features,ids,device)
    with (root/'Ring_fold2.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    split={k:np.array([i for i,r in enumerate(rows) if r['split']==k]) for k in ('fit','val','held')}
    features=np.empty((2,len(rows),256,14,14),dtype='float16')
    net=e.make_resnet().to(device).eval()
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    with torch.no_grad():
        for start in range(0,len(rows),16):
            images=[]
            for r in rows[start:start+16]:
                with Image.open(root/'data'/r['img_path']) as im:
                    im=im.convert('RGB')
                    r['center_brightness']=brightness(im)
                    images.append(np.array(im.resize((224,224),Image.Resampling.BILINEAR)))
            x=torch.from_numpy(np.stack(images)).permute(0,3,1,2).to(device).float()/255
            for flip in (0,1):
                batch=x.flip(-1) if flip else x
                features[flip,start:start+len(images)]=trunk_forward(net,(batch-mean)/std).half().cpu().numpy()
    e.seed(42)
    labels=np.array([int(r['image_anomaly']) for r in rows])
    head=e.fit_head(DefectHead(e.make_resnet()),features,split['fit'],split['val'],labels,35,.0002,7,'Ring',out/'training').to(device)
    scores=predict_head(head,features,np.arange(len(rows)),device)
    threshold=e.select_threshold(labels[split['val']],scores[split['val']])
    for r,s in zip(rows,scores):
        r.update(path=r['img_path'],initial_score=float(s),initial_alarm=int(s>threshold),review=0)
    held=[rows[i] for i in split['held']]
    selected=select_review(held)
    for r in held:r['review']=int(r['path'] in selected)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (out/'initial.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    summary=dict(device=device,threshold=threshold,review_count=len(selected),held=len(held),FP=sum(int(r['image_anomaly'])==0 and r['initial_alarm']==1 for r in held),FN=sum(int(r['image_anomaly'])==1 and r['initial_alarm']==0 for r in held))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__': main()
