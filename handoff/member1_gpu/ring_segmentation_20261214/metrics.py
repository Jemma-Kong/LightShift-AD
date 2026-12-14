"""Fixed scoring protocol and paired diagnostics. All counts use physical specimens."""
import json
import math
from collections import defaultdict
from statistics import mean

import cv2
import numpy as np
from ringdata import (ITEMS,FOLDS,ARMS,SEEDS,DEV,VALID,META,require,mask,read,table,write)


def ap(scores,flags,total):
    """Non-interpolated AP grouping ties. Denominator includes missed positives."""
    if not len(scores):
        return 0.
    order=np.argsort(scores)[::-1]
    values=scores[order]
    last=np.r_[np.flatnonzero(values[1:]!=values[:-1]),len(values)-1]
    tp=flags[order].cumsum(dtype=np.int64)[last]
    return float(np.dot(np.diff(np.r_[0,tp]),tp/(last+1))/total)


def boxes(binary,heat=None):
    n,ids,stats,_=cv2.connectedComponentsWithStats(binary.astype(np.uint8),connectivity=8)
    regions=[]
    for i in range(1,n):
        x,y,w,h,area=map(int,stats[i])
        val=0.
        if heat is not None:
            select=ids[y:y+h,x:x+w]==i
            val=float(heat[y:y+h,x:x+w][select].max())
        regions.append(dict(xyxy=[x,y,x+w,y+h],area=area,score=val))
    return sorted(regions,key=lambda r:-r["score"])


def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda r:(r[2]-r[0])*(r[3]-r[1])
    return intersection/(area(a)+area(b)-intersection)


def match(pred,truth):
    unused=set(range(len(truth)))
    for b in pred:
        value,j=max(((iou(b["xyxy"],truth[k]["xyxy"]),k) for k in unused),default=(0.,-1))
        b["tp"]=int(value>=.5)
        if b["tp"]:
            unused.remove(j)
    return sum(t["tp"] for t in pred)


def auc(rows):
    pos=[t["score"] for t in rows if ITEMS[t["oid"]]["y"]]
    neg=[t["score"] for t in rows if not ITEMS[t["oid"]]["y"]]
    diff=np.asarray(pos)[:,None]-np.asarray(neg)
    return float(np.mean((diff>0)+.5*(diff==0)))


def analyze(out,arm):
    grouped=defaultdict(list)
    raw=[]
    fold_stats=[]
    for f,part in enumerate(FOLDS):
        records=read(out/"predictions"/arm/f"fold{f}.json")
        for seed in [str(x) for x in SEEDS]+["ensemble"]:
            part_rows=[r for r in records if r["seed"]==seed]
            for name,ids in [("cal",part["val_objects"]),("dev",part["held_objects"]),("validation",VALID)]:
                subset=[r for r in part_rows if r["split"]==name]
                require(sorted(r["oid"] for r in subset)==sorted(ids),f"{arm} {f} {seed} {name} coverage")
            normal=[r["score"] for r in part_rows if r["split"]=="cal" and not ITEMS[r["oid"]]["y"]]
            require(len(normal)==4,"Normal calibration count")
            tau=max(normal)
            for r in part_rows:
                require(r["fold"]==f and r["arm"]==arm and np.isfinite(r["score"]),"Score key")
                r.update(threshold=tau,alarm=int(r["score"]>tau),label=ITEMS[r["oid"]]["y"])
                if seed=="ensemble" and r["split"]!="cal":
                    grouped[r["oid"]].append(r)
            for split in ("dev","validation"):
                sub=[r for r in part_rows if r["split"]==split]
                fold_stats.append(dict(arm=arm,fold=f,seed=seed,split=split,threshold=tau,n=len(sub),
                                       auc=auc(sub),fp=sum(x["alarm"] and not x["label"] for x in sub),
                                       fn=sum(x["label"] and not x["alarm"] for x in sub)))
            raw.extend(part_rows)
    folder=out/"analysis"/arm
    table(folder/"scores.csv",raw)
    table(folder/"folds_and_seeds.csv",fold_stats)
    objects=[]
    summaries=[]
    for split,ids in [("dev",DEV),("validation",VALID)]:
        rows=[]
        proposals=defaultdict(list)
        truth_count=defaultdict(int)
        for oid in ids:
            v=grouped[oid]
            require(len(v)==(1 if split=="dev" else 3),oid+" vote count")
            votes=sum(r["alarm"] for r in v)
            alarm=int(votes>len(v)//2)
            item=ITEMS[oid]
            fold=v[0]["fold"] if len(v)==1 else "vote"
            maps=[np.load(out/"maps"/arm/f"f{r['fold']}_{oid}.npy",allow_pickle=False).astype(np.float32) for r in v]
            heat=cv2.resize(np.mean(maps,axis=0),(1024,1024),interpolation=cv2.INTER_LINEAR)
            gt=mask(oid)
            require(np.isfinite(heat).all() and heat.shape==gt.shape,oid+" heat")
            truth=boxes(gt)
            pred=boxes(heat>0,heat)[:3]
            hits=match(pred,truth)
            pix=ap(heat.ravel(),gt.ravel(),int(gt.sum())) if truth else None
            truth_count[fold]+=len(truth)
            proposals[fold].extend(pred)
            rows.append(dict(arm=arm,split=split,oid=oid,fold=fold,label=item["y"],raw_label=item["raw"],
                             votes=votes,alarm=alarm,pixel_AP=pix,gt=len(truth),matched=hits,
                             alarm_and_match=int(alarm and hits>0),n_boxes=len(pred),
                             pred_json=json.dumps(pred,separators=(",",":")),
                             truth_json=json.dumps(truth,separators=(",",":"))))
        ap_values=[]
        for f,count in truth_count.items():
            ps=proposals[f]
            ap_values.append(ap(np.array([b["score"] for b in ps]),np.array([b["tp"] for b in ps]),count))
        pos=[r for r in rows if r["label"]]
        summary=dict(arm=arm,split=split,n=len(rows),positive=len(pos),
                     positive_macro_AP=mean(r["pixel_AP"] for r in pos),
                     alarmed_localized=sum(r["alarm_and_match"] for r in rows),
                     matched=sum(r["matched"] for r in pos),gt=sum(r["gt"] for r in pos),
                     matched_when_alarmed=sum(r["matched"]*r["alarm"] for r in pos),
                     ap50_top3=mean(ap_values),
                     fp=sum(r["alarm"] and not r["label"] for r in rows),
                     fn=sum(r["label"] and not r["alarm"] for r in rows),
                     mean_fold_auc=mean(r["auc"] for r in fold_stats if r["split"]==split and r["seed"]=="ensemble"),
                     raw_fp=sum(r["alarm"] and not r["raw_label"] for r in rows),
                     raw_fn=sum(r["raw_label"] and not r["alarm"] for r in rows))
        summaries.append(summary)
        objects.extend(rows)
        print("Measured",summary,flush=True)
    table(folder/"specimens.csv",objects)
    table(folder/"summary.csv",summaries)
    return summaries,objects


def verify_history(summaries):
    ref=read(META/"historical.json")
    report={}
    for row in summaries:
        refrow=ref[row["split"]]
        differences={k:abs(row[k]-v) for k,v in refrow.items()}
        report[row["split"]]=differences
        for k,v in differences.items():
            require(v<1e-4 if isinstance(refrow[k],float) else v==0,
                    f"Historical CPU replay mismatch {row['split']} {k} {v}")
    return report


def compare(out,by_arm):
    summaries=[]
    differences=[]
    for left,right in [("ours10","unet10"),("ours10","deeplab10"),("unet10","unet1"),("ours10","unet1")]:
        for split in ("dev","validation"):
            a={r["oid"]:r for r in by_arm[left] if r["split"]==split}
            b={r["oid"]:r for r in by_arm[right] if r["split"]==split}
            require(a.keys()==b.keys(),"Incomplete paired contrast")
            pair=[]
            for i in sorted(a):
                u,v=a[i],b[i]
                require((u["label"],u["fold"])==(v["label"],v["fold"]),i)
                pair.append(dict(left=left,right=right,split=split,oid=i,label=u["label"],
                                 delta_AP=u["pixel_AP"]-v["pixel_AP"] if u["label"] else None,
                                 delta_hits=u["matched"]-v["matched"],
                                 delta_alarm_and_match=u["alarm_and_match"]-v["alarm_and_match"],
                                 left_alarm=u["alarm"],right_alarm=v["alarm"]))
            differences.extend(pair)
            d=np.array([r["delta_AP"] for r in pair if r["label"]])
            boots=np.random.default_rng(20261214).choice(d,(10000,len(d)),replace=True).mean(1)
            lo,hi=np.percentile(boots,[2.5,97.5])
            gain=sum(r["delta_alarm_and_match"]==1 for r in pair)
            loss=sum(r["delta_alarm_and_match"]==-1 for r in pair)
            n=gain+loss
            p=min(1.,2*sum(math.comb(n,i) for i in range(min(gain,loss)+1))/2**n)
            summaries.append(dict(left=left,right=right,split=split,n_positive=len(d),
                                  mean_delta_AP=float(d.mean()),bootstrap025=float(lo),bootstrap975=float(hi),
                                  AP_wins=int((d>0).sum()),AP_losses=int((d<0).sum()),
                                  gained_alarm_match=gain,lost_alarm_match=loss,
                                  exact_p_unadjusted=p))
    table(out/"paired.csv",summaries)
    table(out/"paired_by_object.csv",differences)
    return summaries
