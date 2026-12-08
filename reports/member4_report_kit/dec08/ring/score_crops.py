import csv, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18
from torchvision.transforms.functional import pil_to_tensor

out = Path(__file__).resolve().parent
root = out.parent
torch.set_num_threads(4)
model = resnet18()
model.load_state_dict(torch.load(root/'weights/resnet18-f37072fd.pth',weights_only=True))
model.fc = torch.nn.Identity()
model.eval()
with zipfile.ZipFile(sys.argv[1]) as archive:
    p = json.loads(archive.read('study/fold0_timing/B1/predictions.json'))
    threshold = json.loads(archive.read('study/fold0_local/summary.json'))['threshold']
    head = np.load(io.BytesIO(archive.read('study/fold0_local/crop_head.npz')))
with (root/'fold0_initial/initial.csv').open(encoding='utf-8-sig') as f:
    meta = {r['path']:r for r in csv.DictReader(f)}
with (out/'fold0_four_methods.csv').open(encoding='utf-8-sig') as f:
    windows = {(r['path'],r['method']):json.loads(r['windows']) for r in csv.DictReader(f)}
results = []
for r in p:
    path = r['path']
    arms = {'det1':[r['crop_window']] if r['crop_window'] else []}
    for method in ('det3','last3','mid3','mixed'):
        arms[method] = windows.get((path,method),[])
    if r['review']:
        with Image.open(root/'data'/path) as src:
            image = src.convert('RGB')
        w,h = image.size
        low = image.resize((224,224),Image.Resampling.BILINEAR)
    for mode in ('low','original'):
        for method,boxes in arms.items():
            score = 0.
            if boxes:
                patches = []
                for b in boxes:
                    if mode == 'low':
                        box = tuple(v*224/(w if i%2==0 else h) for i,v in enumerate(b))
                        crop = low.resize((96,96),Image.Resampling.BILINEAR,box=box)
                    else:
                        crop = image.resize((96,96),Image.Resampling.BILINEAR,box=tuple(b))
                    patches.append(pil_to_tensor(crop))
                x = torch.stack(patches).float()/255
                x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
                with torch.no_grad():
                    logits=model(x).numpy()@head['coef'].T+head['intercept']
                score=float((1/(1+np.exp(-logits))).max())
            results.append(dict(path=path,object=meta[path]['object_name'],truth=int(meta[path]['image_anomaly']),
                                method=method,mode=mode,score=score,alarm=int(r['initial_alarm'] or score>threshold),ref=r['final_alarm']))
with (out/'fold0_decisions.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,results[0]);writer.writeheader();writer.writerows(results)
for mode in ('low','original'):
    for method in arms:
        g=[r for r in results if r['mode']==mode and r['method']==method]
        print(mode,method,'FP',sum(r['alarm']>r['truth'] for r in g),'FN',sum(r['alarm']<r['truth'] for r in g),'changed',sum(r['ref']!=r['alarm'] for r in g))
