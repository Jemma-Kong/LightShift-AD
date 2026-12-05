"""Paired fit-only RoI sampling. Run one frozen protocol per fold."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from torchvision.ops import box_iou

from detector_run import detector, sample


@torch.no_grad()
def training_features(model, image, target, rng):
    images, targets = model.transform([image], [target])
    features = model.backbone(images.tensors)
    proposals, _ = model.rpn(images, features)
    heads = model.roi_heads
    gt = targets[0]["boxes"]
    boxes = gt if len(gt) else proposals[0]
    if not len(boxes):
        return None
    pooled = heads.box_roi_pool(features, [boxes], images.image_sizes)
    vectors = heads.box_head(pooled)
    if len(gt):
        return vectors.cpu(), None
    scores = heads.box_predictor.cls_score(vectors).softmax(1)[:, 1]
    hard = int(scores.argmax())
    control = rng.randrange(len(boxes))
    return vectors[[hard, control]].cpu(), {
        "boxes_448": boxes[[hard,control]].tolist(),
        "scores": scores[[hard,control]].tolist()
    }


def tune(head, features, labels):
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0001)
    generator = torch.Generator().manual_seed(42)
    for _ in range(3):
        for index in torch.randperm(len(labels), generator=generator).split(32):
            loss = cross_entropy(head(features[index]), labels[index])
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


@torch.no_grad()
def evaluate(model, rows, root, device):
    records = []
    for row in rows:
        im,target = sample(row,root,device)
        det = model([im])[0]
        boxes,scores = det["boxes"], det["scores"]
        overlap = box_iou(boxes,target["boxes"])
        records.append(dict(path=row["img_path"],object=row["object_name"],label=int(row["image_anomaly"]),
                            detectable=row["detectable"],score=max(scores.tolist(), default=0.),
                            scores=scores.tolist(),boxes=boxes.tolist(),
                            ious=overlap.max(1).values.tolist() if overlap.numel() else [0.]*len(boxes)))
    return records


def run(args):
    rows=json.loads(Path(__file__).with_name(f"fold{args.fold}.json").read_text())
    partitions={s:[r for r in rows if r["split"]==s] for s in ("fit","val","held")}
    ids=[{r["object_name"] for r in group} for group in partitions.values()]
    assert [len(x) for x in ids]==[32,8,20] and len(set.union(*ids))==60
    root=args.study_root/"data"
    checkpoint=args.previous/f"det_fold{args.fold}"/"detector.pt"
    model=detector()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    device=args.device
    model.to(device).eval()
    args.out.mkdir(parents=True,exist_ok=False)
    with checkpoint.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    (args.out/"config.json").write_text(json.dumps(dict(fold=args.fold,checkpoint_sha256=digest,seed=42,epochs=3,lr=1e-4)))
    head=model.roi_heads.box_predictor.cls_score
    initial={k:v.detach().clone() for k,v in head.state_dict().items()}
    sets={"random":[],"hard":[]}
    labels=[]
    mining=[]
    rng=random.Random(42)
    for row in partitions["fit"]:
        if str(row["detectable"]).lower()=="false":
            continue
        im,target=sample(row,root,device)
        result=training_features(model,im,target,rng)
        if result is None:
            continue
        vectors,selection=result
        if selection is None:
            for items in sets.values():
                items.append(vectors)
            labels.extend([1]*len(vectors))
        else:
            sets["hard"].append(vectors[:1])
            sets["random"].append(vectors[1:])
            labels.append(0)
            mining.append(dict(path=row["img_path"],**selection))
    assert 0 in labels and 1 in labels
    (args.out/"mining.json").write_text(json.dumps(mining))
    counts=[]
    for arm in ("original","random","hard"):
        head.load_state_dict(initial)
        if arm!="original":
            tune(head,torch.cat(sets[arm]).to(device),torch.tensor(labels,device=device))
        val=evaluate(model,partitions["val"],root,device)
        threshold=max(r["score"] for r in val if not r["label"])
        (args.out/f"{arm}_validation.json").write_text(json.dumps(dict(threshold=threshold,rows=val)))
        held=evaluate(model,partitions["held"],root,device)
        for r in held:
            r["alarm"]=r["score"]>threshold
            r["localized"]=any(s>threshold and u>=0.5 for s,u in zip(r["scores"],r["ious"]))
        (args.out/f"{arm}_held.json").write_text(json.dumps(held))
        counts.append(dict(arm=arm,threshold=threshold,fp=sum(r["alarm"] and not r["label"] for r in held),
            fn=sum(r["label"] and not r["alarm"] for r in held),
            visible_hole_hits=sum(r["localized"] for r in held if r["object"].startswith("hole") and str(r["detectable"]).lower()=="true")))
    with (args.out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,counts[0]);w.writeheader();w.writerows(counts)
    print(counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--study-root",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--fold",type=int,choices=range(3),required=True)
    parser.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    run(parser.parse_args())
