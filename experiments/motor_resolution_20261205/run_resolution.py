"""Baseline-only replay into a new directory, reusing the exact original fitting function."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from torch import nn

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--size',type=int,choices=[224,448],required=True);p.add_argument('--fold',type=int,choices=[0,1,2],required=True);args=p.parse_args()
    root=args.study_root.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(root));e=importlib.import_module('experiment');from models import DefectHead,trunk_forward,predict_head
    assert torch.cuda.is_available(),'Training requires CUDA';torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
    records=json.loads(Path(__file__).with_name('开发标注.json').read_text(encoding='utf8'))
    rows=[r for r in records if r['role']=='train']
    held=np.array([i for i,r in enumerate(rows) if r['development_fold']==args.fold])
    rest=[i for i,r in enumerate(rows) if r['development_fold']!=args.fold]
    rng=np.random.default_rng(42)
    inner=set()
    for label in ('0','1'):
        objects=sorted({rows[i]['object_name'] for i in rest if rows[i]['object_anomaly']==label})
        inner.update(rng.choice(objects,size=4,replace=False))
    train=np.array([i for i in rest if rows[i]['object_name'] not in inner])
    validation=np.array([i for i in rest if rows[i]['object_name'] in inner])
    features=np.lib.format.open_memmap(out/'train_validation_features.npy',mode='w+',dtype='float16',shape=(2,len(rows),256,args.size//16,args.size//16));features[:]=0
    trunk=e.make_resnet().cuda().eval();ids=np.r_[train,validation,held]
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    with torch.no_grad():
        for flip in range(2):
            for start in range(0,len(ids),16):
                current=ids[start:start+16];arrays=[]
                for i in current:
                    with Image.open(root/'data'/rows[i]['img_path']) as image:arrays.append(np.asarray(image.convert('RGB').resize((args.size,args.size),Image.Resampling.BILINEAR)).transpose(2,0,1))
                x=torch.from_numpy(np.ascontiguousarray(np.stack(arrays))).cuda().float()/255
                if flip:x=x.flip(-1)
                features[flip,current]=trunk_forward(trunk,(x-mean)/std).half().cpu().numpy()
    features.flush();del trunk;cache_note='New frozen cache built only for train/validation images; numerical batch effects may prevent bitwise replay'
    e.seed(42);initial=DefectHead(e.make_resnet());y=np.array([int(r['image_anomaly']) for r in rows])
    model=e.fit_head(initial,features,train,validation,y,35,.0002,7,'baseline_only',out/'training')
    scores=predict_head(model.cuda(),features,validation);model.cpu();threshold=e.select_threshold(y[validation],scores)
    e.write(out/'validation_predictions.csv',[{**rows[i],'score':float(s),'threshold':threshold,'predicted':int(s>threshold)} for i,s in zip(validation,scores,strict=True)])
    held_scores=predict_head(model.cuda(),features,held);model.cpu()
    e.write(out/'held_predictions.csv',[{**rows[i],'score':float(s),'threshold':threshold,'predicted':int(s>threshold)} for i,s in zip(held,held_scores,strict=True)])
    net=e.make_resnet();net.layer4.load_state_dict(model.layer4.state_dict());net.fc=nn.Linear(512,1);net.fc.load_state_dict(model.fc.state_dict())
    torch.save({'format_version':1,'state_dict':net.state_dict(),'threshold':threshold,'frozen_trunk_fp16_boundary':True,'input_size':args.size},out/'baseline_resnet18_full.pt')
    e.save(out/'run_metadata.json',{'training_entry':'same experiment.fit_head as original baseline','seed':42,'cache_note':cache_note,'manifest_sha256':e.sha(root/'manifest_1000.csv'),
        'train_rows':train.tolist(),'validation_rows':validation.tolist(),'outer_fold':args.fold,'size':args.size,'outer_metrics':e.metrics(y[held],held_scores,threshold),'validation':e.metrics(y[validation],scores,threshold),'test_evaluated':False})
    print('BASELINE_REPLAY_COMPLETE',out,'test evaluation intentionally separate')

if __name__=='__main__':main()
