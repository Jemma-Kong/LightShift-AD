"""Common training, inference, and timing. Launch via run.py."""
import gc
import os
import platform
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from models import model
from ringdata import (ARMS, FOLDS, SEEDS, STEPS, SIDE, BATCH, ROOT, META, VALID, stack,
                      features, mask, plan, fingerprint, make_batch, require, digest,
                      read, write, tmp, table)


def setup():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def device_info(device):
    import importlib.metadata as packages
    info=dict(device=device,python=platform.python_version(),platform=platform.platform(),
              torch=str(torch.__version__),torchvision=packages.version("torchvision"),
              numpy=np.__version__,opencv=cv2.__version__,cuda=torch.version.cuda,
              cudnn=torch.backends.cudnn.version(),tf32=False,
              cudnn_deterministic=True,precision="FP32")
    if device=="cuda":
        require(torch.cuda.is_available(),"CUDA unavailable. Enable NVIDIA GPU and install paired CUDA torch/torchvision.")
        p=torch.cuda.get_device_properties(0)
        info.update(gpu=p.name,vram_mib=round(p.total_memory/2**20),capability=list(torch.cuda.get_device_capability()))
    return info


def sync(device):
    if device=="cuda":
        torch.cuda.synchronize()


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def input_tensor(oid,arm,device):
    x=features(stack(oid),arm=="unet1")
    return torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to(device,memory_format=torch.channels_last)


def score(heat):
    blur=cv2.blur(heat,(3,3))
    y,x=np.unravel_index(blur.argmax(),blur.shape)
    return float(blur[y,x]),int(x)*2+1,int(y)*2+1


def fit(arm,fold,seed,device,smoke=False):
    torch.manual_seed(seed+1000*fold)
    net=model(arm).to(device)
    num=sum(p.numel() for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,foreach=False)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0002)
    fit_ids=FOLDS[fold]["fit_objects"]
    targets={i:mask(i).reshape(512,2,512,2).max((1,3)) for i in fit_ids}
    batches=plan(fold,seed)
    sample_hash=fingerprint(batches)
    require(sample_hash==read(META/"plans.json")[f"f{fold}_s{seed}"], "Sampling plan drift")
    history=[]
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    for step,batch in enumerate(batches[:1] if smoke else batches,1):
        # CPU smoke uses a small sub-batch only. It never writes a training checkpoint.
        if smoke and device=="cpu":
            batch=batch[:2]
        images,y,windows=make_batch(batch,targets,arm=="unet1")
        x=torch.from_numpy(images).permute(0,3,1,2).to(device)
        labels=torch.from_numpy(y).bool().to(device)
        opt.zero_grad(set_to_none=True)
        output=net(x)[:,0]
        require(output.shape==(len(batch),SIDE,SIDE),"Logit shape")
        pred=torch.stack([output[k,t:t+32,l:l+32] for k,(t,l) in enumerate(windows)])
        pos=F.softplus(-pred[labels]).mean()
        neg=F.softplus(pred[~labels])
        hard=torch.topk(neg,256,sorted=False).values.mean()
        loss=pos+2*neg.mean()+.5*hard
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{arm} fold {fold} seed {seed} step {step}")
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        lr=opt.param_groups[0]["lr"]
        sched.step()
        if step==1 or step%50==0:
            sync(device)
            record=dict(step=step,loss=float(loss.detach()),positive=float(pos.detach()),
                        hard=float(hard.detach()),lr=lr,grad_norm=float(grad),elapsed_s=time.perf_counter()-start)
            history.append(record)
            print(f"{arm} f{fold} s{seed} step {step} loss {record['loss']:.5f} {record['elapsed_s']:.1f}s",flush=True)
    details=dict(arm=arm,fold=fold,seed=seed,parameters=num,plan_sha256=sample_hash,
                 steps=step,batch=len(batch),fit=fit_ids,history=history,
                 train_peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None)
    return net.eval(),details


def fit_file(out,arm,f,s):
    return out/"models"/arm/f"f{f}_s{s}.pt"


def train_one(out,arm,f,s,device):
    p=fit_file(out,arm,f,s)
    meta=p.with_suffix(".json")
    if p.exists() and meta.exists():
        saved=read(meta)
        require(saved["sha256"]==digest(p) and saved["steps"]==STEPS and
                saved["plan_sha256"]==read(META/"plans.json")[f"f{f}_s{s}"],"Checkpoint mismatch "+p.name)
        print("Verified, skipping",arm,p.name,flush=True)
        return
    net,info=fit(arm,f,s,device)
    temp=tmp(p)
    torch.save(net.state_dict(),temp)
    temp.replace(p)
    info["sha256"]=digest(p)
    write(meta,info)
    del net
    release()


def load_model(out,arm,f,s,device,reference=False):
    p=fit_file(out,arm,f,s)
    net=model(arm)
    if reference:
        require(arm=="ours10","Historical weights are only for ours10")
        payload=torch.load(ROOT/"reference"/p.name,map_location="cpu",weights_only=True)
        require((payload["fold"],payload["seed"],payload["arm"],payload["fit"])==
                (f,s,"stack_residual",FOLDS[f]["fit_objects"]),"Historical model mismatch")
        state=payload["weights"]
    else:
        m=read(p.with_suffix(".json"))
        require((m["arm"],m["fold"],m["seed"],m["fit"],m["steps"],m["batch"])==
                (arm,f,s,FOLDS[f]["fit_objects"],STEPS,BATCH) and digest(p)==m["sha256"],"Corrupt run "+p.name)
        state=torch.load(p,map_location="cpu",weights_only=True)
    net.load_state_dict(state,strict=True)
    return net.eval().to(device)


@torch.inference_mode()
def predict(out,arm,fold,device,reference=False):
    info=FOLDS[fold]
    ids=info["val_objects"]+info["held_objects"]+VALID
    require(len(set(ids))==48 and set(ids).isdisjoint(info["fit_objects"]),"Inference roles")
    nets=[load_model(out,arm,fold,s,device,reference) for s in SEEDS]
    rows=[]
    for oid in ids:
        x=input_tensor(oid,arm,device)
        maps=[net(x)[0,0].float().cpu().numpy() for net in nets]
        split="validation" if oid in VALID else ("cal" if oid in info["val_objects"] else "dev")
        for seed,h in zip((*SEEDS,"ensemble"),maps+[np.mean(maps,axis=0)]):
            require(h.shape==(512,512) and np.isfinite(h).all() and np.max(np.abs(h))<65504, "Invalid heat")
            val,px,py=score(h)
            rows.append(dict(arm=arm,fold=fold,seed=str(seed),oid=oid,split=split,score=val,x=px,y=py))
            if seed=="ensemble" and split!="cal":
                p=out/"maps"/arm/f"f{fold}_{oid}.npy"
                with tmp(p).open("wb") as file:
                    np.save(file,h.astype(np.float16),allow_pickle=False)
                tmp(p).replace(p)
    write(out/"predictions"/arm/f"fold{fold}.json",rows)
    print("Prediction",arm,fold,len(rows),flush=True)
    del nets


@torch.inference_mode()
def timing(out,arm,device):
    """One model on resident tensors, no exchange of data with the CPU in timed intervals."""
    records=[]
    for fold in range(3):
        release()
        net=load_model(out,arm,fold,SEEDS[0],device)
        ids=FOLDS[fold]["val_objects"]
        x=[input_tensor(i,arm,device) for i in ids]
        for i in range(12):
            net(x[i%8])
        sync(device)
        torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated()
        for step in range(40):
            start=torch.cuda.Event(enable_timing=True)
            stop=torch.cuda.Event(enable_timing=True)
            start.record()
            z=net(x[step%8])
            stop.record()
            stop.synchronize()
            ms=start.elapsed_time(stop)
            del z
            records.append(dict(arm=arm,fold=fold,repeat=step,oid=ids[step%8],forward_ms=ms))
        peak=torch.cuda.max_memory_allocated()
        for r in records[-40:]:
            r.update(resident_mib=base/2**20,peak_mib=peak/2**20,extra_mib=(peak-base)/2**20)
        del net,x
    table(out/"timings"/(arm+".csv"),records)
    values=[r["forward_ms"] for r in records]
    return dict(forward_ms_median=float(np.median(values)),forward_ms_p95=float(np.percentile(values,95)),
                peak_mib=max(r["peak_mib"] for r in records),extra_mib=max(r["extra_mib"] for r in records))


def smoke_test(device):
    results=[]
    for arm in ARMS:
        release()
        net,summary=fit(arm,0,17,device,smoke=True)
        with torch.inference_mode():
            sample=FOLDS[0]["fit_objects"][0]
            heat=net(input_tensor(sample,arm,device))[0,0].cpu().numpy()
            require(heat.shape==(512,512) and np.isfinite(heat).all(),"Inference failure")
        results.append({k:summary[k] for k in ("arm","parameters","steps","batch","history","train_peak_mib")})
        print("Smoke",arm,summary["parameters"],"parameters, heat",heat.shape,flush=True)
        del net
    return results
