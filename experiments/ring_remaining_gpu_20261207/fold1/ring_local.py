"""Fit the Ring locator and crop head; score selected fold-0 images on GPU."""
import csv
import json
import random
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
import torch
from torchvision.models import resnet18
from torchvision.transforms.functional import pil_to_tensor
from detector_run import detector, sample
from run_crops import pair, encode

root=Path(__file__).resolve().parent
weights=root/'weights/resnet18-f37072fd.pth'

def boxes(row):
    if not row['mask_path'] or row['image_anomaly']=='0':
        return []
    with Image.open(root/'data'/row['mask_path']) as im:
        mask=np.asarray(im.convert('L'))>=128
    components,_=ndimage.label(mask,structure=np.ones((3,3)))
    return [[x.start,y.start,x.stop,y.stop] for y,x in ndimage.find_objects(components)]

def main():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for the 448 detector training phase')
    with (root/'fold1_initial/initial.csv').open() as f: rows=list(csv.DictReader(f))
    fit=[r for r in rows if r['split']=='fit' and r['detectable'].lower()!='false']
    for r in fit:r['boxes_xyxy']=boxes(r)
    if any(r['image_anomaly']=='1' and not r['boxes_xyxy'] for r in fit):
        raise ValueError('Missing fit boxes for visible positive')
    random.seed(42);torch.manual_seed(42)
    model=detector(weights).cuda()
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0002)
    out=root/'fold1_local';out.mkdir(exist_ok=True)
    ckpt=out/'detector.pt'
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt,weights_only=True))
    else:
        order=fit.copy()
        for epoch in range(12):
            model.train()
            for module in model.modules():
                if isinstance(module,torch.nn.BatchNorm2d):module.eval()
            random.shuffle(order)
            for i in range(0,len(order),2):
                images,targets=zip(*(sample(r,root/'data','cuda') for r in order[i:i+2]))
                loss=sum(model(list(images),list(targets)).values())
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                optim.zero_grad();loss.backward();optim.step()
            print('Detector epoch',epoch+1,flush=True)
        tmp=out/'detector.tmp';torch.save(model.state_dict(),tmp);tmp.replace(ckpt)
    model.eval()
    net=resnet18();net.load_state_dict(torch.load(weights,weights_only=True));net.fc=torch.nn.Identity();net.cuda().eval()
    def features(row,box):
        with Image.open(root/'data'/row['img_path']) as im:return encode(net,pair(im.convert('RGB'),box),'cuda')
    normals=[r for r in rows if r['split']=='fit' and r['image_anomaly']=='0']
    rng=random.Random(42);X=[];y=[]
    for r in fit:
        for box in r['boxes_xyxy']:
            normal=rng.choice([n for n in normals if n['illumination']==r['illumination']])
            for row,label in [(r,1),(normal,0)]:
                X.extend(features(row,box));y.extend([label,label])
    head=LogisticRegression(C=1,max_iter=2000,random_state=42).fit(X,y)
    np.savez(out/'crop_head.npz',coef=head.coef_,intercept=head.intercept_)
    def review_score(row):
        with Image.open(root/'data'/row['img_path']) as im:
            image=im.convert('RGB')
            with torch.inference_mode():pred=model([pil_to_tensor(image).cuda().float()/255])[0]
            if not len(pred['boxes']):return 0.
            return float(head.predict_proba(encode(net,[pair(image,pred['boxes'][0].tolist())[0]],'cuda'))[0,1])
    threshold=max(review_score(r) for r in rows if r['split']=='val' and r['image_anomaly']=='0')
    held=[r for r in rows if r['split']=='held']
    for r in held:
        selected=int(r['review'])
        r['crop_score']=review_score(r) if selected else ''
        r['final_alarm']=int(int(r['initial_alarm']) or (selected and r['crop_score']>threshold))
    with (out/'paired_200.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=held[0]);w.writeheader();w.writerows(held)
    summary={'threshold':threshold,'reviewed':sum(int(r['review']) for r in held)}
    for field in ('initial_alarm','final_alarm'):
        summary[field]={k:sum(int(r[field])==a and int(r['image_anomaly'])==b for r in held) for k,a,b in [('FP',1,0),('FN',0,1)]}
    summary['recovered_objects']=sorted({r['object_name'] for r in held if r['image_anomaly']=='1' and r['initial_alarm']=='0' and r['final_alarm']==1})
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)

if __name__=='__main__':main()
