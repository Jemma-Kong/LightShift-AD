"""Portable two-stage inference. No labels, illumination IDs or specimen metadata required."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image,ImageFilter
import torch
from torchvision.models import resnet18

from models import IlluminationAE,IDEC,DefectHead,trunk_forward

class Predictor:
    def __init__(self,bundle,device='cpu',mode='routed'):
        self.bundle=Path(bundle);self.device=device;self.mode=mode
        self.metadata=json.loads((self.bundle/'deployment.json').read_text(encoding='utf-8'))
        self.backbone=resnet18(weights=None)
        self.backbone.load_state_dict(torch.load(self.bundle/'resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
        self.backbone.to(device).eval()
        self.heads={}
        if mode=='global':
            self.threshold=self.metadata['global']['threshold'];self.k=1;self.router=None;self.encoder=None
            self.heads[0]=self._head(self.bundle/'global.pt')
        else:
            self.threshold=self.metadata['routed']['threshold'];self.k=self.metadata['routed']['k']
            self.router=joblib.load(self.bundle/'router.joblib')
            payload=torch.load(self.bundle/'router_encoder.pt',map_location='cpu',weights_only=True)
            if self.router['kind']=='IDEC':
                state=payload['state_dict']
                self.encoder=IDEC(IlluminationAE(False),self.router['centers'],state['mean'].numpy(),state['scale'].numpy())
                self.encoder.load_state_dict(state)
            else:
                self.encoder=IlluminationAE(payload['variational']);self.encoder.load_state_dict(payload['state_dict'])
            self.encoder.to(device).eval()
            for group in range(self.k):self.heads[group]=self._head(self.bundle/'experts'/f'group{group}.pt')
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    def _head(self,path):
        m=DefectHead(self.backbone);m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict']);return m.to(self.device).eval()
    @torch.no_grad()
    def predict(self,paths,batch_size=16):
        records=[]
        for start in range(0,len(paths),batch_size):
            current=paths[start:start+batch_size];light=[];images=[]
            for p in current:
                with Image.open(p) as im:
                    light.append(np.asarray(im.convert('L').resize((64,64),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(2)),dtype=np.float32)[None]/255)
                    images.append(np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)).transpose(2,0,1))
            if self.mode=='global':groups=np.zeros(len(current),dtype=int)
            else:
                x=torch.from_numpy(np.stack(light)).to(self.device)
                if self.router['kind']=='IDEC':
                    z=self.encoder.embedding(x).cpu().numpy();groups=((z[:,None,:]-self.router['centers'][None,:,:])**2).sum(-1).argmin(1)
                else:
                    z=self.encoder.encode(x).cpu().numpy();z=self.router['scaler'].transform(z);groups=self.router['clusterer'].predict(z)
            # Match the CHW-contiguous cache builder instead of selecting channels-last kernels.
            rgb=torch.from_numpy(np.ascontiguousarray(np.stack(images))).to(self.device).float()/255
            # Match the frozen-trunk FP16 cache quantization used for all training/evaluation.
            trunk=trunk_forward(self.backbone,(rgb-self.mean)/self.std).half().float()
            scores=np.empty(len(current))
            for group in np.unique(groups):
                indices=np.flatnonzero(groups==group);scores[indices]=self.heads[int(group)](trunk[indices]).sigmoid().cpu().numpy()
            for path,group,score in zip(current,groups,scores,strict=True):
                records.append({'img_path':str(path),'mode':self.mode,'cluster':int(group),'probability_defect':float(score),'threshold':self.threshold,'predicted':int(score>self.threshold)})
        return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--image',type=Path,action='append')
    p.add_argument('--input-dir',type=Path);p.add_argument('--input-list',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--mode',choices=['routed','global'],default='routed')
    args=p.parse_args();paths=list(args.image or [])
    if args.input_dir:paths.extend(sorted(x for x in args.input_dir.rglob('*') if x.suffix.lower() in ['.png','.jpg','.jpeg','.bmp']))
    if args.input_list:
        for line in args.input_list.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                value=Path(line.strip());paths.append(value if value.is_absolute() else args.input_list.parent/value)
    assert paths,'Provide --image, --input-dir or --input-list';assert all(x.is_file() for x in paths)
    torch.set_num_threads(6)
    predictor=Predictor(args.bundle,args.device,args.mode);records=predictor.predict(paths)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),quoting=csv.QUOTE_ALL);w.writeheader();w.writerows(records)
    print('INFERENCE_COMPLETE',len(records),args.out)

if __name__=='__main__':main()
