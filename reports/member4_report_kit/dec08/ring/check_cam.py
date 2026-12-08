import csv
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18

out = Path(__file__).resolve().parent
root = out.parent
sys.path.insert(0, str(root))
from models import DefectHead, trunk_forward

torch.set_num_threads(4)
net = resnet18(weights=None).eval()
net.load_state_dict(torch.load(root / "weights/resnet18-f37072fd.pth", weights_only=True))
head = DefectHead(net).eval()
head.load_state_dict(torch.load(root / "fold0_initial/training/head.pt", weights_only=True)["state_dict"])
with zipfile.ZipFile(sys.argv[1]) as archive:
    preds = json.loads(archive.read("study/fold0_timing/B1/predictions.json"))
with (root / "fold0_initial/initial.csv").open(encoding="utf-8-sig") as f:
    meta = {r["path"]: r for r in csv.DictReader(f)}
rows = []
for pred in preds:
    if not pred["review"]:
        continue
    path = pred["path"]
    with Image.open(root / "data" / path) as image:
        w, h = image.size
        x = np.array(image.convert("RGB").resize((224,224), Image.Resampling.BILINEAR))
    x = torch.from_numpy(x).permute(2,0,1).float()[None] / 255
    x = (x - x.new_tensor([.485,.456,.406])[None,:,None,None]) / x.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        feat = head.layer4(trunk_forward(net,x).half().float())
        cam = (feat * head.fc.weight.reshape(1,-1,1,1)).sum(1)[0]
        score = (cam.mean() + head.fc.bias[0]).sigmoid().item()
    ref = pred["crop_window"]
    side = ref[2]-ref[0] if ref else 64
    # Dense image grid on bilinearly interpolated CAM, identical side in each arm.
    heat = np.array(Image.fromarray(cam.numpy()).resize((w,h),Image.Resampling.BILINEAR))
    stride = max(1, side//4)
    candidates = []
    for y in range(0,h-side+1,stride):
        for x in range(0,w-side+1,stride):
            candidates.append((float(heat[y+side//2,x+side//2]), (x,y,x+side,y+side)))
    boxes = [b for _,b in sorted(candidates,key=lambda v:-v[0])]
    diverse = []
    for b in boxes:
        if all((max(0,side-abs(b[0]-a[0]))*max(0,side-abs(b[1]-a[1]))) / (2*side**2-max(0,side-abs(b[0]-a[0]))*max(0,side-abs(b[1]-a[1]))) <= .25 for a in diverse):
            diverse.append(b)
        if len(diverse)==3:
            break
    m = meta[path]
    mask = None
    if m["mask_path"]:
        with Image.open(root/"data"/m["mask_path"]) as image:
            mask = np.array(image.convert("L"))>0
        assert mask.shape==(h,w)
    for method,windows in [("det1",[ref] if ref else []),("cam1",boxes[:1]),("cam3",boxes[:3]),("diverse3",diverse)]:
        cover = None
        if mask is not None and mask.any():
            covered = np.zeros_like(mask)
            for x,y,X,Y in windows:
                covered[y:Y,x:X]=True
            cover = float((covered & mask).sum()/mask.sum())
        rows.append(dict(path=path,object=m["object_name"],method=method,frac=cover,windows=json.dumps(windows),score_error=abs(score-pred["initial_score"])))
with (out/"fold0.csv").open("w",newline="",encoding="utf-8-sig") as f:
    writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
for method in ("det1","cam1","cam3","diverse3"):
    cases=[r for r in rows if r["method"]==method and r["frac"] is not None]
    print(method,len(cases),sum(r["frac"]>0 for r in cases),sum(r["frac"]>=.5 for r in cases),len(set(r["object"] for r in cases)))
print("reviewed",len(rows)//4,"max_score_error",max(r["score_error"] for r in rows))
