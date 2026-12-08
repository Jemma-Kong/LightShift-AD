import csv
import io
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18
from torchvision.transforms.functional import pil_to_tensor
from torchvision.ops import box_iou

out = Path(__file__).resolve().parent
root = out.parent
sys.path.insert(0, str(root))
from detector_run import detector
from models import DefectHead, trunk_forward

def window(cx, cy, side, w, h):
    x = min(max(round(cx-side/2), 0), w-side)
    y = min(max(round(cy-side/2), 0), h-side)
    return [x,y,x+side,y+side]

def choose(candidates, initial=()):
    result = list(initial)
    for box in candidates:
        if len(result) >= 3:
            break
        if result and box_iou(torch.tensor([box]).float(),torch.tensor(result).float()).max() > .25:
            continue
        result.append(box)
    return result

def ranked(cam, w, h, side):
    heat = np.asarray(Image.fromarray(cam.detach().numpy()).resize((w,h),Image.Resampling.BILINEAR))
    stride = max(1,side//4)
    points = [(x,y) for y in range(0,h-side+1,stride) for x in range(0,w-side+1,stride)]
    points.sort(key=lambda p: -heat[p[1]+side//2,p[0]+side//2])
    return ([x,y,x+side,y+side] for x,y in points)

torch.set_num_threads(4)
net = resnet18(weights=None).eval()
net.load_state_dict(torch.load(root/"weights/resnet18-f37072fd.pth",weights_only=True))
head = DefectHead(net).eval()
from run_crops import encode
crop_net=resnet18()
crop_net.load_state_dict(net.state_dict())
crop_net.fc=torch.nn.Identity()
crop_net.eval()
results=[]
for fold in range(3):
    key=f"fold{fold}"
    with zipfile.ZipFile(sys.argv[1] if fold==0 else out/"ring_threefold_gpu_20261207_handoff.zip") as z:
        def read(suffix):
            name=next(n for n in z.namelist() if n.endswith("/"+suffix))
            return z.read(name)
        head.load_state_dict(torch.load(io.BytesIO(read(key+"_initial/training/head.pt")),map_location="cpu",weights_only=True)["state_dict"])
        det=detector().eval()
        det.load_state_dict(torch.load(io.BytesIO(read(key+"_local/detector.pt")),map_location="cpu",weights_only=True))
        preds=json.loads(read(key+"_timing/B1/predictions.json"))
        meta={r["img_path"]:r for r in csv.DictReader(io.StringIO(read(key+"_initial/initial.csv").decode("utf-8-sig")))}
        weights=np.load(io.BytesIO(read(key+"_local/crop_head.npz")))
        coef,intercept=weights["coef"],weights["intercept"]
    threshold=json.loads((out/"matched_summary.json").read_text())[fold]["thresholds"][1]
    predictions=preds
    for row in predictions:
        if not row["review"]:
            continue
        path = row["path"]
        with Image.open(root/"data"/path) as source:
            image = source.convert("RGB")
        w,h = image.size
        ref = row["crop_window"]
        side = ref[2]-ref[0] if ref else 64
        with torch.no_grad():
            boxes = det([pil_to_tensor(image).float()/255])[0]["boxes"].tolist()
            small = pil_to_tensor(image.resize((224,224),Image.Resampling.BILINEAR)).float()[None]/255
            small = (small-small.new_tensor([.485,.456,.406])[None,:,None,None])/small.new_tensor([.229,.224,.225])[None,:,None,None]
            middle = trunk_forward(net,small).half().float()
        middle.requires_grad_()
        last = head.layer4(middle)
        logit = head.fc(last.mean((2,3)))
        grad, = torch.autograd.grad(logit.sum(),middle)
        mid_map = (middle * grad.mean((2,3),keepdim=True)).sum(1)[0].relu()
        last_map = (last * head.fc.weight.view(1,-1,1,1)).sum(1)[0]
        det_boxes = [window((x+X)/2,(y+Y)/2,side,w,h) for x,y,X,Y in boxes]
        det3 = choose(det_boxes, [ref] if ref else [])
        methods = {"det1":[ref] if ref else [],"det3":det3,"last3":choose(ranked(last_map,w,h,side)),
                   "mid3":choose(ranked(mid_map,w,h,side)),
                   "mixed":choose(ranked(mid_map,w,h,side),det3[:2])}
        mask = None
        if meta[path]["mask_path"]:
            with Image.open(root/"data"/meta[path]["mask_path"]) as source:
                mask = np.asarray(source.convert("L"))>0
        for method,windows in methods.items():
            frac = None
            if mask is not None and mask.any():
                covered = np.zeros_like(mask)
                for x,y,X,Y in windows:
                    covered[y:Y,x:X] = True
                frac = float((covered & mask).sum()/mask.sum())
            if windows:
                crops=[image.resize((96,96),Image.Resampling.BILINEAR,box=tuple(b)) for b in windows]
                features=encode(crop_net,crops,"cpu")
                logits=features@coef.T+intercept
                score=float((1/(1+np.exp(-logits))).max())
            else:
                score=0.
            results.append(dict(fold=fold,label=int(meta[path]["image_anomaly"]),object=meta[path]["object_name"],score=score,alarm=int(score>threshold),path=path,method=method,windows=json.dumps(windows),fraction=frac,
                                detector_available=len(boxes),actual_crops=len(windows)))
    
with (out/"threefold_candidates.csv").open("w",newline="",encoding="utf-8-sig") as f:
    writer=csv.DictWriter(f,results[0]);writer.writeheader();writer.writerows(results)
for method in ("det1","det3","mixed","mid3","last3"):
    rs=[r for r in results if r["method"]==method]
    positives=[r for r in rs if r["label"]]
    print(method,len(rs),len(positives),"covered",sum((r["fraction"] or 0)>0 for r in positives),"alarms_pos",sum(r["alarm"] for r in positives),"alarms_neg",sum(r["alarm"] for r in rs if not r["label"]))
