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
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    root=args.study_root.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(root));e=importlib.import_module('experiment');from models import DefectHead,trunk_forward,predict_head
    assert torch.cuda.is_available(),'Training requires CUDA';torch.set_num_threads(6);torch.backends.cudnn.benchmark=False
    rows=e.manifest();train=e.ids_for(rows,'train');validation=e.ids_for(rows,'validation');test=e.ids_for(rows,'test')
    assert not(set(train)&set(validation) or set(train)&set(test) or set(validation)&set(test))
    cache=root/'cache/trunk_original_flip.npy'
    if cache.exists():
        reference=e.load(root/'results/environment_and_cache.json')['cache']['trunk_sha256'];assert e.sha(cache)==reference
        features=np.load(cache,mmap_mode='r');cache_note='Original immutable frozen cache reused, SHA256 checked'
    else:
        # Build only train/validation features. Test-image slots remain zero and are never read here.
        features=np.lib.format.open_memmap(out/'train_validation_features.npy',mode='w+',dtype='float16',shape=(2,len(rows),256,14,14));features[:]=0
        trunk=e.make_resnet().cuda().eval();ids=np.r_[train,validation]
        mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        with torch.no_grad():
            for flip in range(2):
                for start in range(0,len(ids),16):
                    current=ids[start:start+16];arrays=[]
                    for i in current:
                        with Image.open(root/'data'/rows[i]['img_path']) as image:arrays.append(np.asarray(image.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)).transpose(2,0,1))
                    x=torch.from_numpy(np.ascontiguousarray(np.stack(arrays))).cuda().float()/255
                    if flip:x=x.flip(-1)
                    features[flip,current]=trunk_forward(trunk,(x-mean)/std).half().cpu().numpy()
        features.flush();del trunk;cache_note='New frozen cache built only for train/validation images; numerical batch effects may prevent bitwise replay'
    e.seed(42);initial=DefectHead(e.make_resnet());y=np.array([int(r['image_anomaly']) for r in rows])
    model=e.fit_head(initial,features,train,validation,y,35,.0002,7,'baseline_only',out/'training')
    scores=predict_head(model.cuda(),features,validation);model.cpu();threshold=e.select_threshold(y[validation],scores)
    e.write(out/'validation_predictions.csv',[{**rows[i],'score':float(s),'threshold':threshold,'predicted':int(s>threshold)} for i,s in zip(validation,scores,strict=True)])
    net=e.make_resnet();net.layer4.load_state_dict(model.layer4.state_dict());net.fc=nn.Linear(512,1);net.fc.load_state_dict(model.fc.state_dict())
    torch.save({'format_version':1,'state_dict':net.state_dict(),'threshold':threshold,'frozen_trunk_fp16_boundary':True},out/'baseline_resnet18_full.pt')
    e.save(out/'run_metadata.json',{'training_entry':'same experiment.fit_head as original baseline','seed':42,'cache_note':cache_note,'manifest_sha256':e.sha(root/'manifest_1000.csv'),
        'train_rows':train.tolist(),'validation_rows':validation.tolist(),'test_rows_not_used':test.tolist(),'validation':e.metrics(y[validation],scores,threshold),'test_evaluated':False})
    print('BASELINE_REPLAY_COMPLETE',out,'test evaluation intentionally separate')

if __name__=='__main__':main()
