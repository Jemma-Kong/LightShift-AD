"""Standalone global baseline inference. Input: pixels only. No router or labels needed."""
import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import resnet18

class BaselinePredictor:
    def __init__(self,checkpoint,device='cpu'):
        self.device=device
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.threshold=float(saved['threshold']);self.model=resnet18(weights=None);self.model.fc=nn.Linear(512,1)
        self.model.load_state_dict(saved['state_dict']);self.model.to(device).eval()
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    @torch.no_grad()
    def predict(self,paths,batch_size=16):
        records=[]
        for start in range(0,len(paths),batch_size):
            subset=paths[start:start+batch_size];arrays=[]
            for p in subset:
                with Image.open(p) as im:arrays.append(np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)).transpose(2,0,1))
            x=torch.from_numpy(np.ascontiguousarray(np.stack(arrays))).to(self.device).float()/255;x=(x-self.mean)/self.std
            m=self.model;x=m.maxpool(m.relu(m.bn1(m.conv1(x))));x=m.layer3(m.layer2(m.layer1(x)))
            # Match the exact frozen-trunk half-precision storage boundary used in original fitting.
            x=x.half().float();scores=m.fc(m.avgpool(m.layer4(x)).flatten(1)).squeeze(1).sigmoid().cpu().tolist()
            records.extend({'img_path':str(p),'probability_defect':float(s),'threshold':self.threshold,'predicted':int(s>self.threshold)} for p,s in zip(subset,scores,strict=True))
        return records

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--image',type=Path,action='append');p.add_argument('--input-dir',type=Path);p.add_argument('--input-list',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=p.parse_args()
    paths=list(args.image or [])
    if args.input_dir:paths.extend(sorted(f for f in args.input_dir.rglob('*') if f.suffix.lower() in ['.png','.jpg','.jpeg','.bmp']))
    if args.input_list:
        for line in args.input_list.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                f=Path(line.strip());paths.append(f if f.is_absolute() else args.input_list.parent/f)
    assert paths and all(p.is_file() for p in paths)
    torch.set_num_threads(6);records=BaselinePredictor(args.checkpoint,args.device).predict(paths)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),quoting=csv.QUOTE_ALL);writer.writeheader();writer.writerows(records)
    print('BASELINE_INFERENCE_COMPLETE',len(records),args.out)

if __name__=='__main__':main()
