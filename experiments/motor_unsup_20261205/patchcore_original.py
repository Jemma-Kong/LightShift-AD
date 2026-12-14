"""First LightShift-AD baseline. PatchCore model and coreset come from Anomalib."""
import argparse
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import anomalib
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from matplotlib import colormaps
import numpy as np
from PIL import Image, ImageDraw
import scipy
from scipy.integrate import trapezoid
from scipy.ndimage import label as components
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
import torchvision
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from torchvision.transforms import v2

SIZE = 256
MAX_CANDIDATES = 8192
BANK_SIZE = 1024
SEED = 42
LAYERS = ["layer2", "layer3"]
WEIGHTS = Wide_ResNet50_2_Weights.IMAGENET1K_V1
TRANSFORM = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                        v2.Normalize(WEIGHTS.transforms().mean, WEIGHTS.transforms().std)])


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_image(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)


def batches(paths, batch_size, device):
    for start in range(0, len(paths), batch_size):
        yield torch.stack([TRANSFORM(read_image(p)) for p in paths[start:start + batch_size]]).to(device)


def read_mask(path, category):
    if path.parent.name == "good":
        return np.zeros((SIZE, SIZE), dtype=bool)
    target = category / "test_public" / "ground_truth" / "bad" / (path.stem + "_mask.png")
    with Image.open(target) as mask, Image.open(path) as image:
        if mask.size != image.size:
            raise ValueError(f"Image and mask dimensions differ: {path}")
        return np.asarray(mask.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0


def image_metrics(records):
    labels = np.array([r["label"] for r in records], dtype=bool)
    scores = [r["score"] for r in records]
    predictions = np.array([r["predicted"] for r in records], dtype=bool)
    normal = int((~labels).sum())
    bad = int(labels.sum())
    fp = int((predictions & ~labels).sum())
    tp = int((predictions & labels).sum())
    return {
        "normal": normal, "anomalous": bad,
        "auroc": float(roc_auc_score(labels, scores)) if normal and bad else None,
        "fp": fp, "fn": bad - tp, "tp": tp, "tn": normal - fp,
        "fpr": fp / normal if normal else None, "recall": tp / bad if bad else None,
    }


def pixel_metrics(masks, maps):
    # Each connected defect gets equal total weight. Negative pixels get weight one.
    truth = masks.ravel()
    if not truth.any() or truth.all():
        return {"pixel_ap": None, "aupro_0.05": None}
    weights = np.ones_like(maps, dtype=np.float32)
    for mask, weight in zip(masks, weights, strict=True):
        regions, count = components(mask, structure=np.ones((3, 3), dtype=np.uint8))
        if count:
            area = np.bincount(regions.ravel())
            weight[mask] = 1 / area[regions[mask]]
    fpr, pro, _ = roc_curve(truth, maps.ravel(), sample_weight=weights.ravel(),
                            drop_intermediate=False)
    limit = 0.05
    stop = np.searchsorted(fpr, limit, side="right")
    boundary = np.interp(limit, fpr[stop - 1:stop + 1], pro[stop - 1:stop + 1])
    return {"pixel_ap": float(average_precision_score(truth, maps.ravel())),
            "aupro_0.05": float(trapezoid(np.r_[pro[:stop], boundary], np.r_[fpr[:stop], limit]) / limit)}


def paired_normal(records):
    groups = {}
    for row in records:
        if row["label"] == 0 and row["light"] != "unknown":
            groups.setdefault(row["scene"], {})[row["light"]] = row
    changes = {}
    for scene, lights in groups.items():
        if "regular" not in lights:
            continue
        regular = lights["regular"]
        for light, row in sorted(lights.items()):
            if light != "regular":
                changes.setdefault(light, []).append(
                    {"scene": scene, "delta_score": row["score"] - regular["score"],
                     "new_false_positive": bool(row["predicted"] and not regular["predicted"])})
    return {light: {"pairs": len(rows), "median_delta_score": float(np.median([r["delta_score"] for r in rows])),
                    "new_false_positives": sum(r["new_false_positive"] for r in rows), "detail": rows}
            for light, rows in changes.items()}


def export_cases(out, category, records, maps, masks):
    bins = {"false_positive": [], "false_negative": [], "true_positive": [], "true_negative": []}
    for idx, row in enumerate(records):
        key = ("true" if row["label"] == row["predicted"] else "false")
        key += "_positive" if row["predicted"] else "_negative"
        bins[key].append(idx)
    selected = []
    for key, indexes in bins.items():
        ordered = sorted(indexes, key=lambda i: records[i]["score"],
                         reverse=key in {"false_positive", "true_positive"})
        budget = 3 if key.startswith("false") else 2
        selected.extend((key, idx) for idx in ordered[:budget])
    candidates = {idx for _, idx in selected}
    for key, indexes in bins.items():
        for idx in indexes:
            if len(selected) >= 8:
                break
            if idx not in candidates:
                selected.append((key, idx))
                candidates.add(idx)
    if not selected:
        return []
    # Use one raw-score color range for every panel within this category.
    lo, hi = float(maps.min()), float(maps.max())
    step = SIZE + 24
    grid = Image.new("RGB", (3 * SIZE, step * len(selected) + 24), (250, 250, 250))
    draw = ImageDraw.Draw(grid)
    for col, title in enumerate(("Input (resized)", "Ground truth", f"Heatmap | {lo:.3g} to {hi:.3g}")):
        draw.text((5 + col * SIZE, 6), title, fill="black")
    cases = []
    for row_no, (key, idx) in enumerate(selected):
        row = records[idx]
        y = 24 + row_no * step
        heat = (colormaps["inferno"]((maps[idx] - lo) / max(hi - lo, 1e-9))[..., :3] * 255).astype("uint8")
        grid.paste(read_image(category / row["path"]), (0, y))
        grid.paste(Image.fromarray(masks[idx].astype("uint8") * 255).convert("RGB"), (SIZE, y))
        grid.paste(Image.fromarray(heat), (2 * SIZE, y))
        draw.text((5, y + SIZE + 5), f"{key} | {Path(row['path']).name} | score {row['score']:.4f}",
                  fill="black")
        cases.append({"kind": key, **row})
    grid.save(out / "cases.jpg", quality=92)
    return cases


@torch.no_grad()
def run(args):
    began = perf_counter()
    # Anomalib's sparse projection samples via scikit-learn as well as torch.
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    category = args.root / args.category
    train = sorted((category / "train" / "good").glob("*.png"))
    val = sorted((category / "validation" / "good").glob("*.png"))
    test = [p for cls in ("good", "bad") for p in sorted((category / "test_public" / cls).glob("*.png"))]
    if not train or len(val) < 2 or not {p.parent.name for p in test} == {"bad", "good"}:
        raise ValueError(f"Incomplete AD 2 data for {category}; train={len(train)} val={len(val)} test={len(test)}")
    masks = np.stack([read_mask(p, category) for p in test])
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "category": args.category, "dataset": args.dataset_label, "seed": SEED,
        "image_size": [SIZE, SIZE], "preprocess": "RGB, bilinear stretch, ImageNet normalization, no crop",
        "backbone": "torchvision wide_resnet50_2, IMAGENET1K_V1", "layers": LAYERS,
        "num_neighbors": 9, "candidate_cap": MAX_CANDIDATES, "bank_cap": BANK_SIZE,
        "batch": args.batch, "threads": args.threads, "device": str(device),
        "anomalib": anomalib.__version__, "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }
    save_json(args.out / "config.json", config)
    save_json(args.out / "split_manifest.json",
              {name: [p.relative_to(category).as_posix() for p in paths]
               for name, paths in (("train", train), ("validation", val), ("test_public", test))})
    print(f"{args.category}: train={len(train)}, validation={len(val)}, test_public={len(test)}, {device}", flush=True)
    model = PatchcoreModel(layers=LAYERS.copy(), backbone=wide_resnet50_2(weights=WEIGHTS)).to(device)
    fit_begin = perf_counter()
    model.train()
    # Cap candidates with a reproducible near-uniform quota per normal image.
    per_image = math.ceil(MAX_CANDIDATES / len(train))
    rng = torch.Generator().manual_seed(SEED)
    candidates = []
    for batch_no, batch in enumerate(batches(train, args.batch, device), 1):
        embedding = model(batch).reshape(len(batch), -1, model.embedding_store[-1].shape[-1])
        model.embedding_store.clear()
        indexes = torch.stack([torch.randperm(embedding.shape[1], generator=rng)[:per_image] for _ in batch])
        candidates.append(embedding[torch.arange(len(batch))[:, None].to(device), indexes.to(device)].flatten(0, 1))
        if batch_no % 8 == 0:
            print(f"Fit: {min(batch_no * args.batch, len(train))}/{len(train)} normal images", flush=True)
    pool = torch.cat(candidates)
    if len(pool) > MAX_CANDIDATES:
        pool = pool[torch.randperm(len(pool), generator=rng)[:MAX_CANDIDATES].to(device)]
    if len(pool) > BANK_SIZE:
        model.embedding_store.append(pool)
        model.subsample_embedding((BANK_SIZE + 0.01) / len(pool))
    else:
        model.memory_bank = pool
    fit_seconds = perf_counter() - fit_begin
    torch.save(model.memory_bank.detach().cpu(), args.out / "memory_bank.pt")
    model.eval()
    val_scores = np.concatenate([model(batch).pred_score.cpu().numpy() for batch in batches(val, args.batch, device)])
    if not np.isfinite(val_scores).all():
        raise ValueError("Non-finite calibration scores")
    threshold = float(val_scores.mean() + 3 * val_scores.std(ddof=0))
    print(f"Fit {fit_seconds:.1f}s, bank={len(model.memory_bank)}, threshold={threshold:.5g}", flush=True)
    save_json(args.out / "calibration.json",
              [{"path": p.relative_to(category).as_posix(), "score": float(s)} for p, s in zip(val, val_scores, strict=True)])
    infer_begin = perf_counter()
    predictions = [model(batch) for batch in batches(test, args.batch, device)]
    scores = torch.cat([p.pred_score for p in predictions]).cpu().numpy()
    maps = torch.cat([p.anomaly_map for p in predictions]).squeeze(1).cpu().numpy()
    if not np.isfinite(scores).all() or not np.isfinite(maps).all():
        raise ValueError("Non-finite evaluation outputs")
    infer_seconds = perf_counter() - infer_begin
    records = []
    for path, score, mask in zip(test, scores, masks, strict=True):
        scene, separator, suffix = path.stem.partition("_")
        records.append({
            "path": path.relative_to(category).as_posix(), "scene": scene,
            "light": suffix if separator and scene.isdigit() else "unknown",
            "label": int(path.parent.name == "bad"), "score": float(score),
            "predicted": int(score > threshold), "positive_mask_pixels_at_256": int(mask.sum()),
        })
    summary = {
        "category": args.category, "dataset": args.dataset_label,
        "counts": {"train": len(train), "validation": len(val), "test_public": len(test)},
        "threshold": threshold, "threshold_rule": "image score, normal validation mean + 3 population std",
        "bank_size": len(model.memory_bank), "candidate_count": len(pool),
        "image": image_metrics(records),
        "image_by_lighting": {key: image_metrics([r for r in records if r["light"] == key])
                              for key in sorted({r["light"] for r in records})},
        "normal_pairs": paired_normal(records), "pixels_256": pixel_metrics(masks, maps),
        "bad_masks_lost_on_resize": sum(r["label"] == 1 and r["positive_mask_pixels_at_256"] == 0 for r in records),
        "fit_seconds": fit_seconds, "public_infer_seconds_includes_image_loading": infer_seconds,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    save_json(args.out / "scores.json", records)
    save_json(args.out / "cases.json", export_cases(args.out, category, records, maps, masks))
    summary["elapsed_seconds"] = perf_counter() - began
    save_json(args.out / "metrics.json", summary)
    print(json.dumps({k: summary[k] for k in ("category", "image", "pixels_256", "elapsed_seconds")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--category", choices=["can", "fabric", "fruit_jelly", "rice", "sheet_metal",
                                                "vial", "wallplugs", "walnuts"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-label", default="MVTec AD 2")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
