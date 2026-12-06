"""GT-free pixel inference for the two supplied deployment paths."""
from pathlib import Path
import importlib.util,time
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.transforms.functional import pil_to_tensor
from scipy.special import expit
from scipy.stats import rankdata
from PIL import Image,ImageStat

@torch.inference_mode()
def initial_score(net,image):
 x=pil_to_tensor(image.resize((224,224),Image.Resampling.BILINEAR)).contiguous().unsqueeze(0).to('cuda').float()/255
 mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None];x=(x-mean)/std
 x=net.maxpool(net.relu(net.bn1(net.conv1(x))));x=net.layer3(net.layer2(net.layer1(x))).half().float()
 return float(net.fc(net.avgpool(net.layer4(x)).flatten(1)).sigmoid().item())

@torch.inference_mode()
def first_candidate(net,image):
 x=pil_to_tensor(image).to('cuda').float()/255;pred=net([x])[0]
 if not len(pred['boxes']):return None
 return pred['boxes'][0].cpu().tolist()

def low_crop(image,box):
 x,y,X,Y=box;w,h=image.size;side=min(w,h,max(64,round(2*max(X-x,Y-y))));left=max(0,min(w-side,round((x+X-side)/2)));top=max(0,min(h-side,round((y+Y-side)/2)));window=(left,top,left+side,top+side)
 low=image.resize((224,224),Image.Resampling.BILINEAR);roi=tuple(v*224/(w if i%2==0 else h) for i,v in enumerate(window))
 return low.resize((96,96),Image.Resampling.BILINEAR,box=roi),window

@torch.inference_mode()
def crop_score(net,image,coef,intercept):
 x=pil_to_tensor(image).contiguous().unsqueeze(0).to('cuda').float()/255;mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None];features=net((x-mean)/std).cpu().numpy()
 return float(expit((features@coef.T+intercept).reshape(-1)[0]))

def brightness(image):
 w,h=image.size;return float(ImageStat.Stat(image.convert('L').crop((w//4,h//4,3*w//4,3*h//4))).mean[0])

def select_review(records):
 released=[r for r in records if not r['initial_alarm']];assert len(released)>=40
 sr=rankdata([r['initial_score'] for r in released],method='average');dr=rankdata([-r['center_brightness'] for r in released],method='average')
 for r,a,b in zip(released,sr,dr):r['score_rank']=float(a);r['darkness_rank']=float(b);r['priority']=float(.75*a+.25*b)
 return {r['path'] for r in sorted(released,key=lambda r:(-r['priority'],r['path']))[:40]}

def load_models(config,path):
 timings={};start=time.perf_counter();payload=torch.load(config['classifier_checkpoint'],map_location='cpu',weights_only=True);assert payload['input_size']==224 and payload['frozen_trunk_fp16_boundary'];classifier=resnet18(weights=None);classifier.fc=nn.Linear(512,1);classifier.load_state_dict(payload['state_dict']);classifier.cuda().eval();torch.cuda.synchronize();timings['classifier_load_seconds']=time.perf_counter()-start;models={'classifier':classifier,'initial_threshold':float(payload['threshold'])}
 if path=='B':
  start=time.perf_counter();spec=importlib.util.spec_from_file_location('received_runtime_detector',config['detector_source']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);det=module.detector();det.load_state_dict(torch.load(config['detector_checkpoint'],map_location='cpu',weights_only=True));det.cuda().eval();torch.cuda.synchronize();timings['detector_load_seconds']=time.perf_counter()-start
  start=time.perf_counter();crop=resnet18(weights=None);crop.load_state_dict(torch.load(config['imagenet_weights'],map_location='cpu',weights_only=True));crop.fc=nn.Identity();crop.cuda().eval();head=np.load(config['crop_head']);models.update({'detector':det,'crop':crop,'coef':head['coef'].copy(),'intercept':head['intercept'].copy(),'crop_threshold':config['crop_threshold']});head.close();torch.cuda.synchronize();timings['crop_net_and_head_load_seconds']=time.perf_counter()-start
 return models,timings
