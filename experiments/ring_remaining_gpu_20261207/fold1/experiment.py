"""Research pipeline: label-free illumination clustering, then per-group supervised experts.

Phases are resumable and preserve their outputs. Test evaluation is a separate
phase and refuses to run before the selection record has been frozen.
"""
import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import warnings

import joblib
import numpy as np
from PIL import Image, ImageFilter, ImageStat
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,average_precision_score,balanced_accuracy_score,calinski_harabasz_score,davies_bouldin_score,roc_auc_score,silhouette_score,f1_score,log_loss
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from models import IlluminationAE,IDEC,DefectHead,trunk_forward,encode_all,predict_head

BASE=Path(__file__).resolve().parent
OUT=BASE/'results';CACHE=BASE/'cache';DEVICE='cuda'
def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def save(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,rows):
    if not rows:return
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),quoting=csv.QUOTE_ALL);w.writeheader();w.writerows(rows)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def seed(n):random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
def manifest():return read(BASE/'manifest_1000.csv')
def ids_for(rows,role):return np.array([i for i,r in enumerate(rows) if r['role']==role])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def make_resnet():
    model=resnet18(weights=None);model.load_state_dict(torch.load(BASE/'weights/resnet18-f37072fd.pth',map_location='cpu',weights_only=True));return model

def prepare_cache():
    assert (BASE/'data_provenance.json').exists(),'Data download incomplete'
    CACHE.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True);rows=manifest()
    protocol=load(BASE/'protocol.json')
    save(OUT/'protocol_frozen.json',{'frozen_at':stamp(),'protocol':protocol,'manifest_sha256':sha(BASE/'manifest_1000.csv')})
    assert len(rows)==1000
    train,val,test=[set(r['object_name'] for r in rows if r['role']==role) for role in ['train','validation','test']]
    assert not(train&val or train&test or val&test)
    # Fixed radiometric scaling preserves absolute brightness; no per-image normalization.
    illumination=np.empty((1000,1,64,64),dtype=np.float32);rgb=np.empty((1000,3,224,224),dtype=np.uint8);brightness=[]
    for i,r in enumerate(rows):
        with Image.open(BASE/'data'/r['img_path']) as im:
            im.verify()
        with Image.open(BASE/'data'/r['img_path']) as im:
            gray=im.convert('L');w,h=gray.size
            brightness.append({'img_path':r['img_path'],'role':r['role'],'object_name':r['object_name'],
                'full_mean':ImageStat.Stat(gray).mean[0],
                'center_mean':ImageStat.Stat(gray.crop((w//4,h//4,3*w//4,3*h//4))).mean[0]})
            illumination[i,0]=np.asarray(gray.resize((64,64),Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(2)),dtype=np.float32)/255.
            rgb[i]=np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)).transpose(2,0,1)
    np.save(CACHE/'illumination.npy',illumination);np.save(CACHE/'rgb_uint8.npy',rgb);write(OUT/'brightness_audit.csv',brightness)
    model=make_resnet().to(DEVICE).eval()
    features=np.lib.format.open_memmap(CACHE/'trunk_original_flip.npy',mode='w+',dtype='float16',shape=(2,1000,256,14,14))
    mean=torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None];std=torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]
    with torch.no_grad():
        for flip in range(2):
            for start in range(0,1000,16):
                x=torch.from_numpy(rgb[start:start+16].copy()).to(DEVICE).float()/255
                if flip:x=x.flip(-1)
                features[flip,start:start+len(x)]=trunk_forward(model,(x-mean)/std).half().cpu().numpy()
            print('TRUNK_CACHE',flip,'1000/1000',flush=True)
    features.flush()
    meta={'prepared_at':stamp(),'gpu':torch.cuda.get_device_name(0),'python':sys.version,'torch':torch.__version__,
        'platform':platform.platform(),'roles':{role:{'images':sum(r['role']==role for r in rows),'objects':len({r['object_name'] for r in rows if r['role']==role})} for role in ['train','validation','test']},
        'cache':{'illumination_shape':list(illumination.shape),'trunk_shape':list(features.shape),'trunk_dtype':'float16','trunk_sha256':sha(CACHE/'trunk_original_flip.npy')},
        'label_audit':'Official image_anomaly used; detectable=False images remain included.'}
    save(OUT/'environment_and_cache.json',meta)
    (OUT/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    print('CACHE_COMPLETE',meta['roles'],flush=True)

def train_ae(x,variational,epochs,name):
    seed(42);model=IlluminationAE(variational).to(DEVICE);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    history=[]
    for epoch in range(epochs):
        model.train();tot=0;reco=0;kls=0
        order=torch.randperm(len(x))
        for start in range(0,len(x),64):
            batch=x[order[start:start+64]].to(DEVICE)
            rec,mu,lv=model(batch);reconstruction=F.mse_loss(rec,batch)
            kl=(-.5*(1+lv-mu.square()-lv.exp()).mean()) if variational else reconstruction.new_tensor(0.)
            loss=reconstruction+.001*kl
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            tot+=loss.item()*len(batch);reco+=reconstruction.item()*len(batch);kls+=kl.item()*len(batch)
        history.append({'epoch':epoch+1,'loss':tot/len(x),'reconstruction':reco/len(x),'kl':kls/len(x)})
        if (epoch+1)%10==0:print('AE_EPOCH',name,history[-1],flush=True)
    folder=OUT/'routers';folder.mkdir(exist_ok=True)
    torch.save({'variational':variational,'state_dict':model.cpu().state_dict()},folder/f'{name}.pt')
    write(OUT/f'{name}_training.csv',history)
    return model.to(DEVICE).eval()

def cluster_predict(router,features):
    if router['kind']=='IDEC':return ((features[:,None,:]-router['centers'][None,:,:])**2).sum(-1).argmin(1)
    return router['clusterer'].predict(features)

def train_idec(ae,x,k,initial,scaler):
    seed(42);model=IDEC(ae,initial,scaler.mean_,scaler.scale_).to(DEVICE)
    optim=torch.optim.Adam(model.parameters(),lr=.0001)
    history=[]
    for epoch in range(15):
        model.eval()
        with torch.no_grad():
            q=torch.cat([model(x[start:start+128].to(DEVICE))[1] for start in range(0,len(x),128)])
            target=q.square()/q.sum(0,keepdim=True).clamp_min(1e-8);target=target/target.sum(1,keepdim=True)
        model.train();order=torch.randperm(len(x));total=0
        for start in range(0,len(x),64):
            indices=order[start:start+64];batch=x[indices].to(DEVICE)
            rec,q,z=model(batch);loss=F.mse_loss(rec,batch)+.1*F.kl_div(q.clamp_min(1e-8).log(),target[indices.to(DEVICE)],reduction='batchmean')
            optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optim.step();total+=loss.item()*len(batch)
        history.append({'epoch':epoch+1,'loss':total/len(x)})
    torch.save({'k':k,'state_dict':model.cpu().state_dict()},OUT/'routers'/f'IDEC_k{k}.pt')
    write(OUT/f'IDEC_k{k}_training.csv',history)
    return model.to(DEVICE).eval()

def bootstrap_stability(z,labels,objects,k,kind):
    unique=np.unique(objects);scores=[]
    for s in [42,43,44]:
        rng=np.random.default_rng(s);chosen=rng.choice(unique,size=math.ceil(.8*len(unique)),replace=False);indices=np.flatnonzero(np.isin(objects,chosen))
        cluster=(GaussianMixture(k,covariance_type='diag',reg_covar=.0001,n_init=3,random_state=s) if kind=='VAE_GMM' else KMeans(k,n_init=10,random_state=s))
        cluster.fit(z[indices]);scores.append(adjusted_rand_score(labels,cluster.predict(z)))
    return float(np.mean(scores)),scores

def cluster_phase():
    assert (OUT/'protocol_frozen.json').exists()
    rows=manifest();train_ids=ids_for(rows,'train');val_ids=ids_for(rows,'validation')
    x=torch.from_numpy(np.load(CACHE/'illumination.npy'));xt=x[train_ids]
    ae=train_ae(xt,False,50,'cae');vae=train_ae(xt,True,60,'vae')
    embeddings={};scalers={}
    for name,model in [('CAE_KMeans',ae),('VAE_GMM',vae)]:
        raw=encode_all(model,x);scaler=StandardScaler().fit(raw[train_ids]);embeddings[name]=scaler.transform(raw);scalers[name]=scaler
    objects=np.array([rows[i]['object_name'] for i in train_ids])
    results=[];routes={}
    for method in ['CAE_KMeans','VAE_GMM','IDEC']:
        for k in range(2,11):
            if method=='IDEC':
                scaler=scalers['CAE_KMeans'];initial=KMeans(k,n_init=20,random_state=42).fit(embeddings['CAE_KMeans'][train_ids]).cluster_centers_
                net=train_idec(ae,xt,k,initial,scaler);z=encode_all(net,x,idec=True)
                router={'kind':'IDEC','k':k,'centers':net.centers.detach().cpu().numpy(),'encoder':f'IDEC_k{k}.pt','scaler':None}
            else:
                z=embeddings[method];cluster=(GaussianMixture(k,covariance_type='diag',reg_covar=.0001,n_init=5,random_state=42) if method=='VAE_GMM' else KMeans(k,n_init=20,random_state=42))
                cluster.fit(z[train_ids]);router={'kind':method,'k':k,'clusterer':cluster,'encoder':'cae.pt' if method=='CAE_KMeans' else 'vae.pt','scaler':scalers[method]}
            labels=cluster_predict(router,z);tr_labels=labels[train_ids];unique,counts=np.unique(tr_labels,return_counts=True)
            collapsed=len(unique)!=k or counts.min()<12
            sil=float(silhouette_score(z[train_ids],tr_labels)) if len(unique)>1 else -1.
            stability,stabilities=bootstrap_stability(z[train_ids],tr_labels,objects,k,method)
            result={'method':method,'k':k,'training_silhouette':sil,'object_bootstrap_ARI':stability,'screen_score':sil+.25*stability,'min_training_cluster':int(counts.min()),'occupied_clusters':len(unique),'collapsed':int(collapsed),
                'calinski_harabasz':float(calinski_harabasz_score(z[train_ids],tr_labels)) if len(unique)>1 else 0.,'davies_bouldin':float(davies_bouldin_score(z[train_ids],tr_labels)) if len(unique)>1 else 0.,'bootstrap_ARIs':json.dumps(stabilities)}
            results.append(result);routes[f'{method}_k{k}']=labels
            joblib.dump(router,OUT/'routers'/f'{method}_k{k}.joblib')
            np.save(OUT/'routers'/f'{method}_k{k}_assignments.npy',labels)
            print('CLUSTER_CANDIDATE',json.dumps(result),flush=True)
    write(OUT/'clustering_search.csv',results)
    shortlist=[]
    for method in ['CAE_KMeans','VAE_GMM','IDEC']:
        ranked=sorted([r for r in results if r['method']==method and not r['collapsed']],key=lambda r:(-r['screen_score'],r['k']))
        ks=sorted({r['k'] for r in ranked[:2]}|{2})
        for k in ks:
            candidate=f'{method}_k{k}';labels=routes[candidate];counts=[];viable=True
            for group in range(k):
                item={'candidate':candidate,'cluster':group}
                for role,ids in [('train',train_ids),('validation',val_ids)]:
                    for truth in [0,1]:
                        ix=[i for i in ids if labels[i]==group and int(rows[i]['image_anomaly'])==truth]
                        item[f'{role}_label{truth}_images']=len(ix);item[f'{role}_label{truth}_objects']=len({rows[i]['object_name'] for i in ix})
                viable &= item['train_label0_images']>=8 and item['train_label1_images']>=8 and item['train_label0_objects']>=4 and item['train_label1_objects']>=4 and item['validation_label0_images']>=2 and item['validation_label1_images']>=2
                counts.append(item)
            write(OUT/f'{candidate}_group_support.csv',counts)
            shortlist.append({'candidate':candidate,'method':method,'k':k,'viable':bool(viable),'screen_score':next(r['screen_score'] for r in results if r['method']==method and r['k']==k)})
    save(OUT/'shortlist_frozen.json',{'frozen_at':stamp(),'rule':'Unsupervised top2 K per method plus K2; label support gates only at supervised stage. Test labels unused.','shortlist':shortlist})
    print('CLUSTERING_COMPLETE',json.dumps(shortlist),flush=True)

def metrics(y,s,t):
    y=np.array(y,dtype=int);s=np.array(s);a=s>t
    return {'threshold':float(t),'n':len(y),'normal':int((y==0).sum()),'defects':int((y==1).sum()),'fp':int((a&(y==0)).sum()),'fn':int((~a&(y==1)).sum()),'tp':int((a&(y==1)).sum()),'tn':int((~a&(y==0)).sum()),
        'recall':float(a[y==1].mean()),'fpr':float(a[y==0].mean()),'balanced_accuracy':float(balanced_accuracy_score(y,a)),'f1':float(f1_score(y,a,zero_division=0)),'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s))}

def select_threshold(y,s):
    values=np.unique(s);ts=np.r_[np.nextafter(values.min(),-np.inf),(values[:-1]+values[1:])/2,values.max(),.5]
    return float(max(ts,key=lambda t:(balanced_accuracy_score(y,s>t),-abs(float(t)-.5))))

def fit_head(initial,features,train_ids,val_ids,y,epochs,lr,patience,label,folder):
    assert len(set(train_ids)&set(val_ids))==0
    seed(42);model=deepcopy(initial).to(DEVICE)
    trainable=list(model.parameters());optim=torch.optim.AdamW(trainable,lr=lr,weight_decay=.0001)
    folder.mkdir(parents=True,exist_ok=True)
    best_key=(-math.inf,-math.inf);best=None;stale=0;history=[]
    target=torch.tensor(y,dtype=torch.float32,device=DEVICE)
    for epoch in range(epochs):
        model.train();order=np.random.permutation(train_ids);total=0
        for start in range(0,len(order),16):
            group=order[start:start+16];flip=np.random.randint(0,2,len(group))
            batch=torch.from_numpy(np.array(features[flip,group],dtype=np.float32)).to(DEVICE)
            logits=model(batch);loss=F.binary_cross_entropy_with_logits(logits,target[group])
            optim.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(trainable,5);optim.step();total+=loss.item()*len(group)
        scores=predict_head(model,features,val_ids);truth=y[val_ids]
        auc=float(roc_auc_score(truth,scores)) if len(np.unique(truth))==2 else .5
        val_loss=float(log_loss(truth,np.clip(scores,1e-6,1-1e-6),labels=[0,1]));key=(auc,-val_loss)
        history.append({'epoch':epoch+1,'train_loss':total/len(train_ids),'validation_auroc':auc,'validation_log_loss':val_loss})
        if key>best_key:
            best_key=key;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
        else:stale+=1
        if (epoch+1)%5==0 or stale>=patience:print('SUPERVISED_EPOCH',label,history[-1],'stale',stale,flush=True)
        if stale>=patience:break
    model.cpu();model.load_state_dict(best)
    delta=float((best['layer4.0.conv1.weight']-initial.state_dict()['layer4.0.conv1.weight'].cpu()).norm())
    torch.save({'state_dict':best,'best_validation_auroc':best_key[0],'epochs_run':len(history),'train_images':len(train_ids),'validation_images':len(val_ids),
        'train_rows':train_ids.tolist(),'validation_rows':val_ids.tolist(),'layer4_weight_delta_l2':delta},folder/'head.pt')
    write(folder/'training.csv',history)
    return model

def supervised_phase():
    assert (OUT/'shortlist_frozen.json').exists()
    rows=manifest();train_ids=ids_for(rows,'train');val_ids=ids_for(rows,'validation')
    assert not (OUT/'test_predictions.csv').exists(),'Refuse model selection after test evaluation'
    features=np.load(CACHE/'trunk_original_flip.npy',mmap_mode='r');y=np.array([int(r['image_anomaly']) for r in rows])
    seed(42);resnet=make_resnet();initial=DefectHead(resnet)
    global_head=fit_head(initial,features,train_ids,val_ids,y,35,.0002,7,'global',OUT/'classifiers/global')
    global_scores=predict_head(global_head.to(DEVICE),features,val_ids);global_head.cpu()
    threshold=select_threshold(y[val_ids],global_scores)
    candidates=[{'candidate':'global','method':'global','k':1,**metrics(y[val_ids],global_scores,threshold)}]
    val_records=[{'candidate':'global',**rows[i],'cluster':0,'score':float(s),'threshold':threshold,'predicted':int(s>threshold)} for i,s in zip(val_ids,global_scores,strict=True)]
    np.save(OUT/'classifiers/global/validation_scores.npy',global_scores)
    for choice in load(OUT/'shortlist_frozen.json')['shortlist']:
        if not choice['viable']:
            print('SKIP_INSUFFICIENT_SUPPORT',choice,flush=True);continue
        name=choice['candidate'];labels=np.load(OUT/'routers'/f'{name}_assignments.npy');scores=np.empty(len(val_ids));folder=OUT/'classifiers'/name
        for cluster in range(choice['k']):
            tr=train_ids[labels[train_ids]==cluster];vi=val_ids[labels[val_ids]==cluster]
            expert=fit_head(global_head,features,tr,vi,y,15,.0001,5,f'{name}/group{cluster}',folder/f'group{cluster}')
            group_scores=predict_head(expert.to(DEVICE),features,vi);expert.cpu()
            positions=np.flatnonzero(labels[val_ids]==cluster);scores[positions]=group_scores
            del expert;torch.cuda.empty_cache()
        threshold=select_threshold(y[val_ids],scores)
        record={'candidate':name,'method':choice['method'],'k':choice['k'],**metrics(y[val_ids],scores,threshold)};candidates.append(record)
        np.save(folder/'validation_scores.npy',scores)
        val_records.extend({'candidate':name,**rows[i],'cluster':int(labels[i]),'score':float(s),'threshold':threshold,'predicted':int(s>threshold)} for i,s in zip(val_ids,scores,strict=True))
        write(OUT/'validation_candidates.csv',candidates);write(OUT/'validation_predictions.csv',val_records)
        print('VALIDATED_PIPELINE',json.dumps(record),flush=True)
    viable=[r for r in candidates if r['candidate']!='global']
    assert viable,'No routed candidate had sufficient support'
    winner=max(viable,key=lambda r:(r['auroc'],r['balanced_accuracy'],-r['k']))
    best=max(candidates,key=lambda r:(r['auroc'],r['balanced_accuracy'],-r['k']))
    write(OUT/'validation_candidates.csv',candidates);write(OUT/'validation_predictions.csv',val_records)
    save(OUT/'selection_frozen.json',{'frozen_at':stamp(),'winning_routed':winner,'best_including_global':best,'global':candidates[0],
        'selection_note':'Routed winner selected only on validation; global retained regardless of whether grouping wins. No test predictions exist at freeze time.'})
    print('SELECTION_FROZEN',json.dumps(winner),flush=True)

def test_phase():
    selection=load(OUT/'selection_frozen.json');assert not (OUT/'test_predictions.csv').exists(),'Test already evaluated; retain the original result'
    rows=manifest();ids=ids_for(rows,'test');features=np.load(CACHE/'trunk_original_flip.npy',mmap_mode='r');y=np.array([int(r['image_anomaly']) for r in rows]);predictions=[];results=[]
    for info in [selection['global'],selection['winning_routed']]:
        name=info['candidate'];labels=np.zeros(len(rows),dtype=int) if name=='global' else np.load(OUT/'routers'/f'{name}_assignments.npy')
        scores=np.empty(len(ids))
        for cluster in range(info['k']):
            indices=ids[labels[ids]==cluster]
            if len(indices)==0:continue
            model=DefectHead(make_resnet());path=OUT/'classifiers'/name/('head.pt' if name=='global' else f'group{cluster}/head.pt')
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict']);model.to(DEVICE)
            scores[np.flatnonzero(labels[ids]==cluster)]=predict_head(model,features,indices);model.cpu();del model
        threshold=info['threshold'];measured=metrics(y[ids],scores,threshold);results.append({'candidate':name,**measured})
        for i,s in zip(ids,scores,strict=True):predictions.append({'candidate':name,**rows[i],'cluster':int(labels[i]),'score':float(s),'threshold':threshold,'predicted':int(s>threshold)})
        print('FINAL_TEST',name,json.dumps(measured),flush=True)
    write(OUT/'test_predictions.csv',predictions);write(OUT/'test_metrics.csv',results)
    save(OUT/'test_evaluated.json',{'evaluated_at':stamp(),'selection_frozen_at':selection['frozen_at'],'candidates':[r['candidate'] for r in results],'test_images':len(ids),'test_objects':len({rows[i]['object_name'] for i in ids}),'note':'This final phase did not update networks, clusters or thresholds.'})
    print('TEST_COMPLETE',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['cache','cluster','supervised','test']);args=parser.parse_args()
    assert torch.cuda.is_available();torch.set_num_threads(6);seed(42)
    torch.backends.cudnn.benchmark=False
    start=time.monotonic();print('PHASE_START',args.phase,stamp(),flush=True)
    {'cache':prepare_cache,'cluster':cluster_phase,'supervised':supervised_phase,'test':test_phase}[args.phase]()
    print('PHASE_END',args.phase,stamp(),'seconds',time.monotonic()-start,flush=True)

if __name__=='__main__':main()
