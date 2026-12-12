"""Paired crop verification using frozen ImageNet features and one shared linear head."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torchvision.models import resnet18
from torchvision.transforms.functional import pil_to_tensor


def pair(im,box):
    x,y,X,Y=box
    w,h=im.size
    side=min(w,h,max(64,round(2*max(X-x,Y-y))))
    left=max(0,min(w-side,round((x+X-side)/2)))
    top=max(0,min(h-side,round((y+Y-side)/2)))
    window=(left,top,left+side,top+side)
    low=im.resize((224,224),Image.Resampling.BILINEAR)
    low_window=tuple(v*224/(w if i%2==0 else h) for i,v in enumerate(window))
    return [source.resize((96,96),Image.Resampling.BILINEAR,box=roi) for source,roi in [(low,low_window),(im,window)]]


def encode(net,crops,device):
    batch=torch.stack([pil_to_tensor(im) for im in crops]).to(device).float()/255
    mean=batch.new_tensor([.485,.456,.406])[None,:,None,None]
    std=batch.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        return net((batch-mean)/std).cpu().numpy()


def run(study,out,device):
    net=resnet18()
    net.load_state_dict(torch.load(study/"weights/resnet18-f37072fd.pth",map_location="cpu",weights_only=True))
    net.fc=torch.nn.Identity()
    net.to(device).eval()
    out.mkdir(parents=True,exist_ok=False)
    summary=[]
    for fold in range(3):
        rows=json.loads(Path(__file__).with_name(f"fold{fold}.json").read_text())
        def features(row,box):
            with Image.open(study/"data"/row["img_path"]) as im:
                return encode(net,pair(im.convert("RGB"),box),device)
        fit=[r for r in rows if r["split"]=="fit"]
        positives=[(r,b) for r in fit if r["image_anomaly"]=="1" and str(r["detectable"]).lower()!="false" for b in r["boxes_xyxy"]]
        normals=[r for r in fit if r["image_anomaly"]=="0"]
        rng=random.Random(42)
        # Match positions and illumination of positives on normal training objects.
        X=[];y=[]
        for row,box in positives:
            normal=rng.choice([r for r in normals if r["illumination"]==row["illumination"]])
            for r,label in [(row,1),(normal,0)]:
                X.extend(features(r,box));y.extend([label,label])
        head=LogisticRegression(C=1,max_iter=2000,random_state=42).fit(X,y)
        np.savez(out/f"crop_head{fold}.npz",coef=head.coef_,intercept=head.intercept_)
        for role in ["val","held"]:
            table=[]
            for row in rows:
                if row["split"]!=role:continue
                scores=[0.,0.]
                if row["candidate"]:
                    scores=head.predict_proba(features(row,row["candidate"][0]))[:,1].tolist()
                table.append(dict(path=row["img_path"],label=int(row["image_anomaly"]),alarm224=row["alarm224"],
                                  review=row["review"],low=scores[0],original=scores[1]))
            if role=="val":
                thresholds={k:max(r[k] for r in table if r["label"]==0) for k in ["low","original"]}
                (out/f"thresholds{fold}.json").write_text(json.dumps(thresholds))
            else:
                for k,t in thresholds.items():
                    for r in table:r[k+"_alarm"]=bool(r["alarm224"] or (r["review"] and r[k]>t))
                    summary.append(dict(fold=fold,arm=k,review=sum(r["review"] for r in table),
                        fp=sum(r[k+"_alarm"] and not r["label"] for r in table),
                        fn=sum(not r[k+"_alarm"] and r["label"] for r in table)))
            with (out/f"{role}{fold}.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f,table[0]);writer.writeheader();writer.writerows(table)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--study-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    torch.set_num_threads(4)
    run(args.study_root,args.out,args.device)
