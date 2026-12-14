"""Ring A000. 80 physical specimens. No test manifest or test pixels."""
import csv
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
META = ROOT / "meta"
SEEDS = (17, 29, 43)
STEPS, BATCH, SIDE = 300, 12, 256
ARMS = ("ours10", "unet1", "unet10", "deeplab10")
cv2.setNumThreads(1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def tmp(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    return p.with_name(p.name + ".part")


def write(p, obj):
    t = tmp(p)
    t.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                 encoding="utf-8", newline="\n")
    t.replace(p)


def table(p, rows):
    t = tmp(p)
    with t.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    t.replace(p)


FOLDS = read(META / "folds.json")
ITEMS = {r["oid"]:r for r in read(META / "items.json")}
DEV = [k for k,v in ITEMS.items() if v["split"] == "dev"]
VALID = [k for k,v in ITEMS.items() if v["split"] == "validation"]


@lru_cache(maxsize=80)
def stack(oid):
    return np.load(ROOT / "cache" / (oid + ".npy"), mmap_mode="r", allow_pickle=False)


def mask(oid):
    with np.load(ROOT / "cache" / (oid + "_gt.npz"), allow_pickle=False) as z:
        return z["mask"]


def check_data():
    require(len(ITEMS)==len(read(META/"items.json"))==80, "Duplicate or missing specimen")
    require((len(DEV),len(VALID)) == (60,20) and set(DEV).isdisjoint(VALID), "Roles")
    require([sum(ITEMS[i]["y"] for i in part) for part in (DEV,VALID)] == [29,9], "Labels")
    require([r["fold"] for r in FOLDS]==[0,1,2], "Three folds required")
    seen=[]
    for part in FOLDS:
        splits=[part[f"{s}_objects"] for s in ("fit","val","held")]
        require([len(t) for t in splits]==[32,8,20] and sorted(sum(splits,[]))==sorted(DEV),
                "Specimen leakage between fit, calibration and held")
        require(sum(ITEMS[i]["y"] for i in splits[1])==4, "Expected four normal calibrators")
        seen.extend(splits[2])
    require(sorted(seen)==sorted(DEV),"Each development specimen must be held out once")
    png = read(META/"png_sha256.json")
    names = [f for item in ITEMS.values() for f in item["images"]]
    require(len(names)==len(set(names))==len({png[f] for f in names})==800,
            "Expected 800 distinct A000 images")
    for oid,item in ITEMS.items():
        require([s.split("/")[-1] for s in item["images"]]==[f"A000_I{i:02d}.png" for i in range(1,11)], oid)
        a,b = stack(oid),mask(oid)
        for x,key,shape in [(a,"stack",(512,512,10)), (b,"mask",(1024,1024))]:
            require(x.shape==shape and x.dtype==np.uint8,oid+" "+key)
            require(hashlib.sha256(x.tobytes()).hexdigest()==item[key+"_sha256"],"Cache mismatch "+oid)
        require(int(b.max())==item["y"] and int(b.sum())==item["area"],"Mask "+oid)
    return {"development":60,"validation":20,"test":0,"unique_images":800,"held_once":True}


def features(gray, single=False):
    a = gray[:,:,:1].astype(np.float32) if single else gray.astype(np.float32)
    raw = a / 128 - .5
    smooth = cv2.GaussianBlur(a, (0, 0), 1.5).reshape(a.shape)
    detail = np.clip(8 * (a-smooth) / (smooth+12), -3, 3)
    if single:
        raw = np.repeat(raw,10,axis=2)
        detail = np.repeat(detail,10,axis=2)
    return np.concatenate([raw,detail],axis=2)


def plan(fold,seed):
    """Exactly the 12 Dec centers. Sample once in fit order, independently of the model."""
    rng=np.random.default_rng(seed+1000*fold)
    fit = FOLDS[fold]["fit_objects"]
    defects,fg={},{}
    for oid in fit:
        m=mask(oid).reshape(512,2,512,2).max((1,3))
        if m.any():
            defects[oid]=np.argwhere(m)
        fg[oid]=np.argwhere(stack(oid)[::4,::4].mean(2)>40)*4
    pos=list(defects)
    neg=[oid for oid in fit if oid not in defects]
    batches=[]
    for _ in range(STEPS):
        batch=[]
        for _ in range(BATCH//3):
            p=pos[rng.integers(len(pos))]
            point=defects[p][rng.integers(len(defects[p]))]
            start=np.clip(point+rng.integers(-9,10,2)-24,0,512-48)
            n=neg[rng.integers(len(neg))]
            b=neg[rng.integers(len(neg))]
            other=np.clip(fg[b][rng.integers(len(fg[b]))]-24,0,512-48)
            for oid,(y,x) in [(p,start),(n,start),(b,other)]:
                batch.append([oid,int(y)+8,int(x)+8])
        batches.append(batch)
    return batches


def fingerprint(plan):
    return hashlib.sha256(json.dumps(plan,separators=(",",":")).encode()).hexdigest()


def make_batch(samples, targets, single):
    # Context is shifted inward only at image boundaries. Scored pixels never shift.
    images=np.empty((len(samples),SIDE,SIDE,20),dtype=np.float32)
    labels,windows=[],[]
    for k,(oid,y,x) in enumerate(samples):
        y0,x0=(min(512-SIDE,max(0,t-(SIDE-32)//2)) for t in (y,x))
        images[k]=features(stack(oid)[y0:y0+SIDE,x0:x0+SIDE],single)
        labels.append(targets[oid][y:y+32,x:x+32])
        windows.append((y-y0,x-x0))
    return images,np.stack(labels),windows
