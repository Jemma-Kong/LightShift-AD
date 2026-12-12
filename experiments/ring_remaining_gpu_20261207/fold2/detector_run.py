import argparse
import csv
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import resnet18
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.ops import box_iou
from torchvision.transforms.functional import pil_to_tensor


def detector(weights=None):
    net = resnet18()
    if weights:
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(name.startswith("layer4."))
    backbone = BackboneWithFPN(net, {f"layer{i}": str(i-1) for i in range(1,5)},
                               [64,128,256,512], 128)
    anchors = AnchorGenerator(((8,), (16,), (32,), (64,), (128,)), ((0.5,1.,2.),)*5)
    return FasterRCNN(backbone, num_classes=2, min_size=448, max_size=448,
                      rpn_anchor_generator=anchors, box_score_thresh=0.001,
                      box_detections_per_img=50)


def sample(row, root, device):
    with Image.open(root/row["img_path"]) as im:
        image = pil_to_tensor(im.convert("RGB")).to(device).float()/255
    boxes = torch.tensor(row["boxes_xyxy"], dtype=torch.float32, device=device).reshape(-1,4)
    return image, {"boxes":boxes, "labels":torch.ones(len(boxes),dtype=torch.int64,device=device)}


@torch.no_grad()
def predict(model, rows, root, device):
    model.eval()
    result = []
    for row in rows:
        image,target = sample(row,root,device)
        pred = model([image])[0]
        boxes,scores = pred["boxes"],pred["scores"]
        overlaps = box_iou(boxes,target["boxes"])
        best = overlaps.max(dim=1).values.tolist() if overlaps.numel() else [0.]*len(boxes)
        result.append(dict(path=row["img_path"],object=row["object_name"],light=row["illumination"],
                           label=int(row["image_anomaly"]),detectable=row["detectable"],
                           score=float(scores[0]) if len(scores) else 0.,baseline=row["baseline"],
                           boxes=boxes.cpu().tolist(),scores=scores.cpu().tolist(),ious=best))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--study-root",type=Path,required=True)
    parser.add_argument("--fold",type=int,choices=range(3),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for three-fold study")
    random.seed(42)
    torch.manual_seed(42)
    root=args.study_root/"data"
    rows=json.loads(Path(__file__).with_name(f"fold{args.fold}.json").read_text())
    fit=[r for r in rows if r["split"]=="fit" and str(r["detectable"]).lower()!="false"]
    val=[r for r in rows if r["split"]=="val"]
    held=[r for r in rows if r["split"]=="held"]
    args.out.mkdir(parents=True,exist_ok=False)
    model=detector(args.study_root/"weights/resnet18-f37072fd.pth").cuda()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=0.0002)
    for epoch in range(12):
        model.train()
        for module in model.modules():
            if isinstance(module,torch.nn.BatchNorm2d):
                module.eval()
        random.shuffle(fit)
        for i in range(0,len(fit),2):
            images,targets=zip(*(sample(r,root,"cuda") for r in fit[i:i+2]))
            loss=sum(model(list(images),list(targets)).values())
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print("epoch",epoch+1,"last batch loss",loss.item(),flush=True)
    torch.save(model.state_dict(),args.out/"detector.pt")
    dev=predict(model,val,root,"cuda")
    thresholds={k:max(r[k] for r in dev if not r["label"]) for k in ("score","baseline")}
    (args.out/"thresholds.json").write_text(json.dumps(thresholds))
    for name,results in [("val",dev),("held",predict(model,held,root,"cuda"))]:
        for r in results:
            r["detector_alarm"]=r["score"]>thresholds["score"]
            r["baseline_alarm"]=r["baseline"]>thresholds["baseline"]
            r["localized"]=any(s>thresholds["score"] and i>=0.5 for s,i in zip(r["scores"],r["ious"]))
        (args.out/f"{name}.json").write_text(json.dumps(results))
        print(name,"n",len(results),"FP/FN",[(sum(r[k] and not r["label"] for r in results),
              sum(r["label"] and not r[k] for r in results)) for k in ("baseline_alarm","detector_alarm")],
              "visible hole images localized",sum(r["localized"] for r in results if r["object"].startswith("hole") and str(r["detectable"]).lower()=="true"),flush=True)


if __name__=="__main__":
    main()
