"""Frozen PatchCore comparisons for dark-only brightness and sharpness."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from screen_low_light import read_category, write_rows


METHODS = ("A", "brightness_full", "brightness_local", "sharpness_full", "sharpness_local")
TILE = 64
STRIDE = 16
GAMMA = 0.7
SIGMA = 1.2
AMOUNT = 0.6


def read_rgb(root, sample):
    with Image.open(root / sample) as im:
        return np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR),
                          dtype=np.float32) * np.float32(1 / 255)


def load_detector(args, export):
    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

    with args.bank.open("rb") as stream:
        bank_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if bank_hash != export["bank_sha256"]:
        raise ValueError("The supplied bank does not match the original category v4 bank.")
    assert importlib.metadata.version("anomalib") == export["anomalib"]
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1
    model = PatchcoreModel(layers=export["layers"], backbone=wide_resnet50_2(weights=weights),
                           num_neighbors=export["image_score_neighbors"]).to(device).eval()
    bank = torch.load(args.bank, weights_only=True, map_location=device)
    assert list(bank.shape) == export["bank_shape"] and bank.dtype == torch.float32
    assert torch.isfinite(bank).all()
    model.memory_bank = bank
    mean = torch.tensor(weights.transforms().mean, device=device)[None, :, None, None]
    std = torch.tensor(weights.transforms().std, device=device)[None, :, None, None]

    @torch.inference_mode()
    def score(images):
        batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().to(device)
        result = model((batch - mean) / std)
        values = result.pred_score.flatten().cpu().tolist()
        heatmaps = result.anomaly_map[:, 0].cpu().numpy()
        if not np.isfinite(values).all() or not np.isfinite(heatmaps).all():
            raise ValueError("Non-finite inference output.")
        return list(zip(values, heatmaps, strict=True))

    return score, {"bank_sha256": bank_hash, "versions": {
        name: importlib.metadata.version(name) for name in ("anomalib", "torch", "torchvision", "numpy", "Pillow", "scipy")}}


def candidate(heat, roi):
    left, top, right, bottom = roi
    positions = [(x, y) for y in range(top, bottom - TILE + 1, STRIDE)
                 for x in range(left, right - TILE + 1, STRIDE)]
    x, y = max(positions, key=lambda p: heat[p[1]:p[1]+TILE, p[0]:p[0]+TILE].mean())
    return x, y, x + TILE, y + TILE


def blend(rgb, enhanced, box):
    left, top, right, bottom = box
    edge = np.minimum(np.arange(TILE), np.arange(TILE)[::-1])
    alpha = np.clip(edge / 8, 0, 1).astype(np.float32)
    alpha = (alpha[:, None] * alpha[None, :])[:, :, None]
    result = rgb.copy()
    region = np.s_[top:bottom, left:right]
    result[region] = rgb[region] * (1 - alpha) + enhanced[region] * alpha
    return result


def detect(rgb, roi, score):
    (baseline_score, baseline_heat), = score([rgb])
    assert baseline_heat.shape == rgb.shape[:2] == (256, 256)
    box = candidate(baseline_heat, roi)
    bright = np.power(rgb, GAMMA)
    smooth = gaussian_filter(rgb, sigma=(SIGMA, SIGMA, 0.0), mode="reflect")
    sharp = np.clip(rgb + AMOUNT * (rgb - smooth), 0, 1)
    inputs = [bright, blend(rgb, bright, box), sharp, blend(rgb, sharp, box)]
    return [(baseline_score, baseline_heat), *score(inputs)], box


def read_truth(root, row):
    image = root / row["id"]
    mask_path = image.parents[1] / "ground_truth" / image.parent.name / f"{image.stem}_mask.png"
    if not row["label"]:
        return np.zeros((256, 256), dtype=bool)
    with Image.open(mask_path) as original:
        assert original.size == (row["original_width"], row["original_height"])
        mask = np.asarray(original.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
    assert mask.sum() == row["mask_256_pixels"]
    return mask


def save_report(args, samples, scored, threshold):
    predictions = []
    summary = []
    transitions = []
    for row, evaluations, box in scored:
        mask = read_truth(args.images, row)
        left, top, right, bottom = box
        prior_alarm = evaluations[0][0] > threshold
        case = {m: h for m, (_, h) in zip(METHODS, evaluations, strict=True)}
        sample = Path(row["id"])
        np.savez_compressed(args.out / (sample.parent.name + "_" + sample.stem + "_maps.npz"),
                            mask=mask, box=np.asarray(box), **case)
        for method, (value, heat) in zip(METHODS, evaluations, strict=True):
            alarm = value > threshold
            peaks = heat == heat.max()
            pred = {"scene_id": row["scene_id"], "sample_id": row["id"], "label": row["label"],
                    "method": method, "score": value, "threshold": threshold, "alarm": int(alarm),
                    "A_alarm": int(prior_alarm), "box": f"{left} {top} {right} {bottom}",
                    "mask_pixels": int(mask.sum()),
                    "candidate_mask_coverage": float(mask[top:bottom, left:right].sum() / mask.sum()) if mask.any() else "",
                    "peaks_at_max": int(peaks.sum()), "peaks_inside": int((peaks & mask).sum()) if mask.any() else "",
                    "inside_mean": float(heat[mask].mean()) if mask.any() else "",
                    "outside_mean": float(heat[~mask].mean()) if (~mask).any() else ""}
            predictions.append(pred)
            if prior_alarm != alarm:
                change = ("rescued" if alarm else "new_FN") if row["label"] else ("new_FP" if alarm else "removed_FP")
                transitions.append(dict(pred, change=change))
    for method in METHODS:
        rows = [p for p in predictions if p["method"] == method]
        counts = Counter((p["label"], p["alarm"]) for p in rows)
        summary.append({"method": method, "images": len(rows), "objects": len({r["scene_id"] for r in rows}),
                        "TP": counts[1, 1], "FP": counts[0, 1], "TN": counts[0, 0], "FN": counts[1, 0]})
    write_rows(args.out / "dark_predictions.csv", predictions)
    write_rows(args.out / "dark_summary.csv", summary)
    if transitions:
        write_rows(args.out / "dark_transitions.csv", transitions)
    else:
        (args.out / "dark_transitions.csv").write_text("scene_id,sample_id,method,change\n", encoding="utf-8")
    assert len(predictions) == len(samples) * len(METHODS)


def main(detector_loader=load_detector):
    import zipfile
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "images", "bank", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--category", required=True, choices=("sheet_metal", "can", "vial"))
    parser.add_argument("--split", default="development", choices=("development", "check"))
    parser.add_argument("--roi", type=int, nargs=4, required=True, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    left, top, right, bottom = args.roi
    if not (0 <= left < right <= 256 and 0 <= top < bottom <= 256
            and right - left >= TILE and bottom - top >= TILE):
        parser.error("Supply a part rectangle within the 256x256 detector input, at least 64x64.")
    with zipfile.ZipFile(args.cache) as archive:
        manifest, threshold, model_info = read_category(archive, args.category)
    samples = [r for r in manifest if r["role"] == args.split and r["light"] == "underexposed"]
    assert len(samples) == len({r["scene_id"] for r in samples})
    if not samples:
        raise ValueError(f"No {args.split} underexposure samples.")
    score, info = detector_loader(args, model_info)
    scored = []
    baseline_audit = []
    for row in samples:
        rgb = read_rgb(args.images, row["id"])
        evaluations, box = detect(rgb, args.roi, score)
        baseline = evaluations[0][0]
        if (abs(baseline - row["raw_score"]) > 2e-5
                or (baseline > threshold) != (row["raw_score"] > threshold)):
            raise ValueError(f"Baseline does not match cache for {row['id']}: {baseline} vs {row['raw_score']}")
        baseline_audit.append({"sample_id": row["id"], "cached_A": row["raw_score"], "rerun_A": float(baseline),
                               "absolute_error": abs(float(baseline) - row["raw_score"]),
                               "alarm": int(baseline > threshold)})
        scored.append((row, evaluations, box))
    args.out.mkdir(parents=True, exist_ok=False)
    save_report(args, samples, scored, threshold)
    write_rows(args.out / "baseline_audit.csv", baseline_audit)
    # For bright views, all methods deliberately reuse the exact cached baseline.
    unchanged = [{"sample_id": r["id"], "scene_id": r["scene_id"], "light": r["light"],
                  "score_all_methods": r["raw_score"], "alarm_all_methods": int(r["raw_score"] > threshold)}
                 for r in manifest if r["role"] == args.split and r["light"] != "underexposed"]
    write_rows(args.out / "unchanged_other_lights.csv", unchanged)
    settings = dict(info, category=args.category, split=args.split, threshold=threshold, comparison="strict >",
                    roi=args.roi, tile=TILE, stride=STRIDE, gamma=GAMMA, sharp_sigma=SIGMA,
                    sharp_amount=AMOUNT, device=args.device,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out / "run_config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
