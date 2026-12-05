"""Off-timer duplicate-batch diagnostic; formal inference remains batch1."""
from pathlib import Path
import csv,json
import numpy as np
import torch
from torchvision.transforms.functional import pil_to_tensor
from PIL import Image
from runtime_models import load_models
BASE=Path(__file__).resolve().parent
@torch.inference_mode()
def main():
 torch.set_num_threads(6);torch.backends.cudnn.benchmark=False;config=json.loads((BASE/'configs/fold0.json').read_text(encoding='utf-8'));models,_=load_models(config,'A');net=models['classifier'];pred=json.loads((BASE/'pilot_A1_contiguous/predictions.json').read_text(encoding='utf-8'));refs={r['img_path']:r for r in csv.DictReader((BASE/'initial224_fold0.csv').open(encoding='utf-8-sig'))};chosen=sorted(pred,key=lambda r:abs(r['initial_score']-float(refs[r['path']]['score'])),reverse=True)[:2];output=[]
 for row in chosen:
  with Image.open(Path(config['image_root'])/row['path']) as im:x=pil_to_tensor(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)).contiguous().cuda().float()/255
  for prefix_batch in [1,8,16,32]:
   batch=x.unsqueeze(0).repeat(prefix_batch,1,1,1);mean=batch.new_tensor([.485,.456,.406])[None,:,None,None];std=batch.new_tensor([.229,.224,.225])[None,:,None,None];z=(batch-mean)/std;z=net.maxpool(net.relu(net.bn1(net.conv1(z))));z=net.layer3(net.layer2(net.layer1(z))).half().float()[:1]
   for head_batch in [1,8,32]:
    feature=z.repeat(head_batch,1,1,1);score=float(net.fc(net.avgpool(net.layer4(feature)).flatten(1)).sigmoid()[0].item());reference=float(refs[row['path']]['score']);output.append({'path':row['path'],'prefix_batch':prefix_batch,'head_batch':head_batch,'score':score,'frozen_reference':reference,'delta':score-reference})
 with (BASE/'batch_numeric_probe.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
 print('OFF_TIMER_BATCH_NUMERIC_PROBE_COMPLETE',min(abs(r['delta']) for r in output),flush=True)
if __name__=='__main__':main()
