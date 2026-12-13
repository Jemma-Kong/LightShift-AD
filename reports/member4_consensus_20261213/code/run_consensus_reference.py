import argparse, csv, hashlib, json, os, sys, time, zipfile, urllib.request
from pathlib import Path
import numpy as np

REPO='https://github.com/Jemma-Kong/LightShift-AD/releases/download/'
ASSETS=[('ring-fold0-results-20261206','ring_fold0_gpu_20261206_handoff.zip','2024ac1e746d4df19a68946f2e78c9f7829402e2a78805bb654752644a7769ff'),('ring-threefold-results-20261207','ring_threefold_gpu_20261207_handoff.zip','786f5036114af0de9f39c80d42312027eda8bd1aaaa0102407655980179ecce3')]
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def table(p,rows):
    if not rows: return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def fetch(cache,folds):
    for tag,name,digest in ASSETS[:(2 if any(f>0 for f in folds) else 1)]:
        p=cache/name
        if not p.exists():
            print('Downloading',name,flush=True);tmp=p.with_suffix('.part');urllib.request.urlretrieve(REPO+tag+'/'+name,tmp)
            if sha(tmp)!=digest:raise ValueError('Download hash mismatch: '+name)
            tmp.replace(p)
        if sha(p)!=digest:raise ValueError('Archive hash mismatch: '+name)
        dest=cache/p.stem
        if not (dest/'.complete').exists(): unpack(p,dest);(dest/'.complete').touch()
def unpack(p,dest):
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if not (dest/n).resolve().is_relative_to(dest.resolve()):raise ValueError('Unsafe ZIP path')
        z.extractall(dest)
def discover(root,cache,folds,download):
    if download:fetch(cache,folds)
    # Extract matching local handoffs automatically, not arbitrary ZIPs.
    for p in list(root.rglob('*.zip')):
        if cache in p.parents:continue
        if 'ring' not in p.name.lower():continue
        try:
            with zipfile.ZipFile(p) as z:
                if not any(n.endswith(('Ring_fold0.csv','Ring_fold1.csv','Ring_fold2.csv','classifier.pt','training/head.pt')) for n in z.namelist()):continue
            dest=cache/('local_'+sha(p)[:16])
            if not (dest/'.complete').exists():unpack(p,dest);(dest/'.complete').touch()
        except zipfile.BadZipFile:continue
    files=[p for p in root.rglob('*') if p.is_file()]
    return files

def fit_scale(x,fallback=None):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):raise ValueError('Empty fit-normal calibration')
    m=float(np.median(x));s=float(1.4826*np.median(abs(x-m)))
    if s<=1e-8:s=fallback if fallback is not None else float(np.std(x))
    return m,max(float(s),1e-8)
def z(x,p):return (x-p[0])/p[1]
def top(x,k):return float(np.mean(sorted(x,reverse=True)[:k]))
def score(rows,emb,logits,elapsed):
    groups={}
    for i,r in enumerate(rows):groups.setdefault(r['object_name'],[]).append(i)
    roles={};audit=[]; objects=[]; per=[]
    for obj,ids in sorted(groups.items()):
        rr=[rows[i] for i in ids];spl={r['split'] for r in rr};views={r['view'] for r in rr};lights=[r['illumination'] for r in rr]
        if len(spl)!=1 or len(views)!=1 or len(set(lights))!=len(lights):raise ValueError('Split/view/light conflict: '+obj)
        label=max(int(r['image_anomaly']) for r in rr);orig=sorted({r['object_anomaly'] for r in rr})
        a=dict(object_id=obj,split=next(iter(spl)),view_id=next(iter(views)),object_eval_label=label,original_object_labels='|'.join(orig),n_lights=len(ids),missing_lights='',label_conflict=any((1 if str(v).lower() in ('true','1') else 0 if str(v).lower() in ('false','0') else int(v))!=label for v in orig))
        roles[obj]=a['split'];audit.append(a)
        e=emb[ids];norm=np.linalg.norm(e,axis=1,keepdims=True)
        if np.any(norm<=1e-12):raise ValueError('Zero embedding '+obj)
        e=e/norm;d=np.full(len(ids),np.nan)
        if len(ids)>1:
            c=e.sum(0)-e;cn=np.linalg.norm(c,axis=1)
            if np.any(cn<=1e-12):raise ValueError('Zero consensus '+obj)
            d=1-np.clip((e*c).sum(1)/cn,-1,1)
        objects.append(dict(**a,ids=ids,raw=d,lights=lights,C=top(logits[ids],1),C2=top(logits[ids],2),runtime_ms=float(sum(elapsed[ids]))))
    expected=set().union(*(set(o['lights']) for o in objects))
    for a,o in zip(audit,objects):a['missing_lights']=o['missing_lights']='|'.join(sorted(expected-set(o['lights'])))
    fit=[o for o in objects if o['split']=='fit' and o['object_eval_label']==0];pool=[v for o in fit for v in o['raw'] if np.isfinite(v)]
    global_p=fit_scale(pool);lp={};counts={}
    for light in sorted(expected):
        x=[v for o in fit for l,v in zip(o['lights'],o['raw']) if l==light and np.isfinite(v)];counts[light]=len(x)
        lp[light]=fit_scale(x,global_p[1]) if len(x)>=3 else global_p
    for o in objects:
        d=o['raw'];adj=np.array([z(v,lp[l]) for v,l in zip(d,o['lights'])]);o['adj']=adj
        for key,vec,k in [('D',adj,1),('D_raw',d,1),('D2',adj,2)]:o[key]=top(vec,k) if len(d)>1 else None
    scales={k:fit_scale([o[k] for o in fit if o[k] is not None]) for k in ['C','C2','D','D_raw','D2']}
    for o in objects:
        o['fallback']=o['n_lights']<2
        for k in ['D','D_raw','D2']:
            if o[k] is None:o[k]=scales[k][0]+z(o['C' if k!='D2' else 'C2'],scales['C' if k!='D2' else 'C2'])*scales[k][1]
        o['F']=(z(o['C'],scales['C'])+z(o['D'],scales['D']))/2
        o['F2']=(z(o['C2'],scales['C2'])+z(o['D2'],scales['D2']))/2
    methods=['C','D','F','D_raw','C2','D2','F2'];val=[o for o in objects if o['split']=='val' and not o['object_eval_label']]
    if not val:raise ValueError('No val-normal objects')
    th={k:max(o[k] for o in val) for k in methods};out=[]
    for o in objects:
        a={k:v for k,v in o.items() if k not in ('ids','raw','lights','adj')};a['max_logit_light']=o['lights'][int(np.argmax(logits[o['ids']]))];a['max_residual_light']=o['lights'][int(np.argmax(o['adj']))] if not o['fallback'] else ''
        for k in methods:a[k+'_threshold']=th[k];a[k+'_alarm']=int(o[k]>th[k])
        out.append(a)
        for j,i in enumerate(o['ids']):
            r=rows[i];per.append(dict(split=o['split'],object_id=o['object_id'],view_id=r['view'],light_id=r['illumination'],path=r['img_path'],image_label=int(r['image_anomaly']),object_eval_label=o['object_eval_label'],k=o['n_lights'],selected=1,logit=float(logits[i]),raw_residual=float(o['raw'][j]) if not o['fallback'] else '',adjusted_residual=float(o['adj'][j]) if not o['fallback'] else '',runtime_ms=float(elapsed[i])))
    return out,per,audit,dict(light_parameters=lp,light_counts=counts,global_normal=global_p,fit_object_scales=scales,val_normal_objects=len(val),thresholds=th,min_light_samples=3,scale_floor=1e-8),methods

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--fold',choices=['0','1','2','all'],default='0');p.add_argument('--download',action='store_true');p.add_argument('--device',default='auto');p.add_argument('--out',type=Path,default=Path('member4_results'));a=p.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);cache=root/'member4_cache';cache.mkdir(exist_ok=True);folds=list(range(3)) if a.fold=='all' else [int(a.fold)]
    files=discover(root,cache,folds,a.download)
    import torch
    from torchvision.models import resnet18
    from PIL import Image,ImageDraw
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    torch.set_num_threads(4);held_all=[];metrics=[];pairs=[];held_ids=set()
    for fold in folds:
        key=f'fold{fold}';folder=out/key;folder.mkdir(exist_ok=True)
        manifests=[p for p in files if p.name==f'Ring_fold{fold}.csv']+[p for p in files if p.name=='initial.csv' and key+'_initial' in p.parts]
        if not manifests:raise FileNotFoundError(f'Missing Ring_fold{fold}.csv or {key}_initial/initial.csv under {root}')
        rows=read(manifests[0]);required={'img_path','object_name','image_anomaly','object_anomaly','illumination','view','split'}
        if rows and 'img_path' not in rows[0] and 'path' in rows[0]:
            for r in rows:r['img_path']=r['path']
        if not rows or not required<=rows[0].keys():raise ValueError('Manifest missing fields: '+str(required-set(rows[0] if rows else [])))
        if len(rows)!=600 or len({r['img_path'] for r in rows})!=600:raise ValueError('Expected 600 unique manifest images')
        for s,n in [('fit',32),('val',8),('held',20)]:
            if len({r['object_name'] for r in rows if r['split']==s})!=n:raise ValueError('Unexpected split '+s)
        if set(r['split'] for r in rows)!={'fit','val','held'}:raise ValueError('Unexpected split role')
        hs={r['object_name'] for r in rows if r['split']=='held'}
        if hs&held_ids:raise ValueError('Held object overlap')
        held_ids|=hs
        candidates=[p for p in files if p.name=='classifier.pt' and key+'_timing' in p.parts]
        heads=[p for p in files if p.name=='head.pt' and key+'_initial' in p.parts]
        weights=[p for p in files if p.name=='resnet18-f37072fd.pth']
        if not candidates and not (heads and weights):raise FileNotFoundError('Missing frozen classifier or head+ImageNet weights for '+key+'; use --download')
        # Standard ResNet18 architecture matches the source's trunk/layer4/linear split.
        net=resnet18(weights=None);net.fc=torch.nn.Linear(512,1)
        if candidates:
            checkpoint=candidates[0];state=torch.load(checkpoint,map_location='cpu',weights_only=True);state=state.get('state_dict',state);net.load_state_dict(state,strict=True)
        else:
            checkpoint=heads[0];base=resnet18(weights=None);base.load_state_dict(torch.load(weights[0],map_location='cpu',weights_only=True),strict=True);state=base.state_dict();head=torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict'];state.update(head);net.load_state_dict(state,strict=True)
        net.to(device).eval();net.requires_grad_(False)
        paths=[];index={}
        for f in files:
            if f.suffix.lower() in ('.png','.jpg','.jpeg','.bmp'):index.setdefault(f.name,[]).append(f)
        for r in rows:
            rel=Path(r['img_path'].replace('\\','/'));hits=[f for f in index.get(rel.name,[]) if f.as_posix().endswith('/'+rel.as_posix())]
            if not hits:raise FileNotFoundError('Missing original image: '+str(rel)+' under '+str(root)+'; original Ring 600-image input ZIP or extracted data must be present. Model release does not contain full images.')
            paths.append(hits[0])
        emb=[];logits=[];elapsed=[]
        def sync():
            if device.startswith('cuda'):torch.cuda.synchronize()
        def infer(path):
            with Image.open(path) as im:x=np.array(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
            x=torch.from_numpy(x).permute(2,0,1).float()[None].to(device)/255
            x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
            with torch.inference_mode():
                x=net.layer3(net.layer2(net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x))))))).half().float()
                e=net.layer4(x).mean((2,3));l=net.fc(e)
            return e.cpu().numpy()[0],float(l.item())
        for _ in range(5):infer(paths[0])
        for i,path in enumerate(paths):
            sync();t=time.perf_counter();e,l=infer(path);sync();elapsed.append((time.perf_counter()-t)*1000);emb.append(e);logits.append(l)
            if (i+1)%100==0:print(key,i+1,'/600',flush=True)
        emb=np.asarray(emb);logits=np.asarray(logits);elapsed=np.asarray(elapsed)
        if emb.shape!=(600,512) or not np.isfinite(emb).all() or not np.isfinite(logits).all():raise ValueError('Invalid model output')
        # Verify against archived initial scores when available, before interpreting results.
        refs=[p for p in files if p.name=='initial.csv' and key+'_initial' in p.parts];check={}
        if refs:
            rr=read(refs[0]);ref={r.get('img_path',r.get('path')):r.get('initial_score') for r in rr};diff=[abs(float(ref[r['img_path']])-float(1/(1+np.exp(-np.clip(l,-80,80))))) for r,l in zip(rows,logits) if ref.get(r['img_path']) not in (None,'')]
            if diff:
                check={'n':len(diff),'max_probability_difference':max(diff)}
                if max(diff)>0.02:raise ValueError('Archived initial probability mismatch >0.02; check original preprocessing/checkpoint: '+str(check))
        np.savez_compressed(folder/'features.npz',embedding=emb,logit=logits,path=np.asarray([r['img_path'] for r in rows]))
        t=time.perf_counter();obj,per,audit,cal,methods=score(rows,emb,logits,elapsed);aggregation_ms=(time.perf_counter()-t)*1000
        for rr in (obj,per,audit):
            for r in rr:r.update(category='Ring',fold=fold,seed=42)
        table(folder/'objects.csv',obj);table(folder/'per_light.csv',per);table(folder/'audit.csv',audit)
        table(folder/'object_methods.csv',[dict(category='Ring',fold=fold,split=r['split'],object_id=r['object_id'],view_id=r['view_id'],object_eval_label=r['object_eval_label'],method=m,k=r['n_lights'],seed=42,score=r[m],threshold=r[m+'_threshold'],alarm=r[m+'_alarm'],runtime_ms=r['runtime_ms']) for r in obj for m in methods])
        dump(folder/'calibration.json',cal);dump(folder/'provenance.json',dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),manifest=str(manifests[0]),manifest_sha256=sha(manifests[0]),device=device,feature='layer4 global average pool; layer3 fp16 roundtrip',source_commit='bb3eb14 (fold1/2 input protocol); archive hashes identify exact checkpoints',reference_score_check=check,aggregation_all_splits_ms=aggregation_ms,timing='decode+preprocess+forward batch1; 5 warmups; shared encoding cost, aggregation separate'))
        held=[r for r in obj if r['split']=='held'];held_all.extend(held)
        # Case sheets: candidates only, visibility requires human review.
        by={r['object_id']:[] for r in held}
        for r,path in zip(per,[paths[next(i for i,x in enumerate(rows) if x['img_path']==r['path'])] for r in per]):
            if r['split']=='held':by[r['object_id']].append((r,path))
        cases=[]
        for o in held:
            y=o['object_eval_label'];c=o['C_alarm'];f=o['F_alarm'];items=by[o['object_id']];visible=sum(r['image_label'] for r,_ in items)
            tags=[]
            if y and visible==1:tags.append('single_positive_label_candidate')
            if y and visible==len(items):tags.append('all_positive_labels_candidate')
            if not y and (o['D_alarm'] or f):tags.append('normal_false_alarm')
            if y and c and not f:tags.append('new_miss')
            if y and not c and f:tags.append('recovered')
            if not tags:continue
            sheet=Image.new('RGB',(5*200,((len(items)+4)//5)*185),'white');draw=ImageDraw.Draw(sheet)
            for j,(r,path) in enumerate(items):
                with Image.open(path) as im:im=im.convert('RGB');im.thumbnail((195,145));x=j%5*200;y0=j//5*185;sheet.paste(im,(x,y0));draw.text((x,y0+145),f"L{r['light_id']} y={r['image_label']} C={r['logit']:.2f}",fill='black');draw.text((x,y0+160),f"D={r['adjusted_residual']}",fill='black')
            name='case_'+hashlib.sha256(o['object_id'].encode()).hexdigest()[:12]+'.png';sheet.save(folder/name);cases.append(dict(object_id=o['object_id'],tags='|'.join(tags),file=name))
        table(folder/'cases.csv',cases)
    for group,rs in [(str(f),[r for r in held_all if r['fold']==f]) for f in folds]+[('pooled',held_all)]:
        for m in methods:
            pos=sum(r['object_eval_label'] for r in rs);neg=len(rs)-pos;fn=sum(r['object_eval_label']==1 and not r[m+'_alarm'] for r in rs);fp=sum(r['object_eval_label']==0 and r[m+'_alarm'] for r in rs);metrics.append(dict(fold=group,method=m,n=len(rs),positive=pos,negative=neg,FN=fn,FP=fp,sensitivity=(pos-fn)/pos if pos else '',mean_shared_encode_ms=float(np.mean([r['runtime_ms'] for r in rs]))))
        for m in methods:
            if m=='C':continue
            for label in (0,1):
                sub=[r for r in rs if r['object_eval_label']==label];good=[r['object_id'] for r in sub if r['C_alarm']!=label and r[m+'_alarm']==label];bad=[r['object_id'] for r in sub if r['C_alarm']==label and r[m+'_alarm']!=label];pairs.append(dict(fold=group,method=m,label=label,n=len(sub),corrected=len(good),new_errors=len(bad),corrected_ids='|'.join(good),new_error_ids='|'.join(bad)))
    table(out/'held_objects.csv',held_all);table(out/'metrics.csv',metrics);table(out/'paired_changes.csv',pairs);print('DONE',out)
if __name__=='__main__':main()
