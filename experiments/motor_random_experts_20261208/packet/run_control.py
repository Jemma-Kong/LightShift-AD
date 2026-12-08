"""Run inside the original Motor GPU environment; writes a new result directory."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--study", required=True, type=Path)
p.add_argument("--out", required=True, type=Path)
args = p.parse_args()
pack = Path(__file__).resolve().parent
root = args.study.resolve()
sys.path.insert(0, str(pack))
import experiment as e
import numpy as np
import torch
from models import DefectHead, predict_head

e.BASE = root
rows = e.manifest()
assert e.read(pack / "manifest_1000.csv") == rows
cache = root / "cache/trunk_original_flip.npy"
assert e.sha(cache) == e.load(pack / "environment_and_cache.json")["cache"]["trunk_sha256"]
features = np.load(cache, mmap_mode="r")
assert torch.cuda.is_available()
initial = DefectHead(e.make_resnet())
ck = torch.load(root / "results/classifiers/global/head.pt", map_location="cpu", weights_only=True)
initial.load_state_dict(ck["state_dict"])
train, val, test = (e.ids_for(rows, role) for role in ("train", "validation", "test"))
assert set(ck["train_rows"]) == set(train) and set(ck["validation_rows"]) == set(val)
truth = np.array([int(row["image_anomaly"]) for row in rows])
routes = e.read(pack / "routes.csv")
args.out.mkdir(parents=True, exist_ok=False)
summary = []
for seed in (17, 29, 43):
    mapping = {r["img_path"]: int(r["group"]) for r in routes if int(r["seed"]) == seed}
    labels = np.array([mapping[r["img_path"]] for r in rows])
    heads = []
    scores = np.empty(len(rows))
    folder = args.out / str(seed)
    for group in (0, 1):
        tr = train[labels[train] == group]
        vi = val[labels[val] == group]
        head = e.fit_head(initial, features, tr, vi, truth, 15, .0001, 5, str(group), folder / str(group))
        scores[vi] = predict_head(head.cuda(), features, vi)
        heads.append(head.cpu())
    threshold = e.select_threshold(truth[val], scores[val])
    e.save(folder / "threshold.json", {"validation_threshold": threshold})
    for group, head in enumerate(heads):
        ids = test[labels[test] == group]
        scores[ids] = predict_head(head.cuda(), features, ids)
        head.cpu()
    e.write(folder / "predictions.csv", [{**rows[i], "group": int(labels[i]), "score": float(scores[i]),
            "predicted": int(scores[i] > threshold)} for i in np.r_[val, test]])
    summary.append({"seed": seed, **e.metrics(truth[test], scores[test], threshold)})
    e.write(args.out / "summary.csv", summary)
