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

out = Path(__file__).resolve().parent
root = out.parent
sys.path.insert(0, str(root))
from detector_run import detector
from run_crops import pair, encode

def member(archive, suffix):
    hits = [n for n in archive.namelist() if n.endswith("/"+suffix)]
    assert len(hits)==1,(suffix,hits)
    return archive.read(hits[0])

torch.set_num_threads(4)
net = resnet18()
net.load_state_dict(torch.load(root/"weights/resnet18-f37072fd.pth",weights_only=True))
net.fc = torch.nn.Identity()
net.eval()
all_rows = []
report = []
for fold in range(3):
    key = f"fold{fold}"
    with zipfile.ZipFile(sys.argv[1 if fold==0 else 2]) as archive:
        det = detector().eval()
        det.load_state_dict(torch.load(io.BytesIO(member(archive,key+"_local/detector.pt")),map_location="cpu",weights_only=True))
        head = np.load(io.BytesIO(member(archive,key+"_local/crop_head.npz")))
        meta_text = member(archive,key+"_initial/initial.csv").decode("utf-8-sig")
        meta = {r["img_path"]:r for r in csv.DictReader(io.StringIO(meta_text))}
        held = json.loads(member(archive,key+"_timing/B1/predictions.json"))
        old = json.loads(member(archive,key+"_local/summary.json"))["threshold"]
    def scores(path, box=None, infer=False):
        with Image.open(root/"data"/path) as source:
            im = source.convert("RGB")
        if infer:
            with torch.inference_mode():
                boxes = det([pil_to_tensor(im).float()/255])[0]["boxes"]
            box = boxes[0].tolist() if len(boxes) else None
        if box is None:
            return [0.,0.]
        logits = encode(net,pair(im,box),"cpu") @ head["coef"].T + head["intercept"]
        return (1/(1+np.exp(-logits))).ravel().tolist()
    val = [p for p,r in meta.items() if r["split"]=="val" and int(r["image_anomaly"])==0]
    vals = []
    for path in val:
        s = scores(path,infer=True)
        vals.append(s)
        all_rows.append(dict(fold=fold,split="val_normal",path=path,truth=0,low=s[0],original=s[1]))
    thresholds = np.max(vals,axis=0)
    stats = {}
    for row in held:
        path = row["path"]
        truth = int(meta[path]["image_anomaly"])
        s = scores(path,row["candidate"]) if row["review"] else [0.,0.]
        rec = dict(fold=fold,split="held",path=path,truth=truth,low=s[0],original=s[1],object=meta[path]["object_name"],initial=int(row["initial_alarm"]),reference=int(row["final_alarm"]))
        for name,idx,threshold in [("low_matched",0,thresholds[0]),("orig_matched",1,thresholds[1]),("low_fixed",0,old),("orig_fixed",1,old)]:
            alarm = int(row["initial_alarm"] or (row["review"] and s[idx]>threshold))
            rec[name]=alarm
            fp,fn=stats.get(name,(0,0))
            stats[name]=(fp+int(alarm>truth),fn+int(alarm<truth))
        all_rows.append(rec)
    assert len(held)==200 and len(set(r["path"] for r in held))==200
    summary=dict(fold=fold,val_normal=len(val),thresholds=thresholds.tolist(),old=old,stats=stats)
    report.append(summary)
    print(json.dumps(summary),flush=True)
    (out/"matched_summary.json").write_text(json.dumps(report,indent=2))
    with (out/"matched_per_image.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in all_rows for k in r)))
        writer.writeheader();writer.writerows(all_rows)
