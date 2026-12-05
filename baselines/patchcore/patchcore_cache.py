"""LightShift-AD v4. Inspect the data, build a bank from a manifest, or export fixed-bank predictions."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from PIL import Image
import torch

import baseline as b

CATEGORIES = ("vial", "can", "sheet_metal")
EVAL_ROLES = ("calibration", "development", "check")
ROLES = ("train", *EVAL_ROLES)
EXPECTED = {"vial": (291, 41, 35, 105), "can": (412, 46, 72, 90), "sheet_metal": (137, 19, 24, 90)}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_write(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def metadata(path):
    number, sep, lighting = path.stem.partition("_")
    return (number, lighting) if sep and number.isdigit() else (path.stem, "unknown")


def new_directory(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def scan(root, category, out, require_complete):
    folder = root / category
    partitions = {
        ("train", "good"): sorted((folder / "train/good").glob("*.png")),
        ("validation", "good"): sorted((folder / "validation/good").glob("*.png")),
        ("test_public", "good"): sorted((folder / "test_public/good").glob("*.png")),
        ("test_public", "bad"): sorted((folder / "test_public/bad").glob("*.png")),
    }
    counts = tuple(map(len, partitions.values()))
    if any(n == 0 for n in counts) or (require_complete and counts != EXPECTED[category]):
        raise ValueError(f"{category}: actual {counts}, expected {EXPECTED[category]} (train/calibration/public good/bad)")
    roles = {}
    for quality in ("good", "bad"):
        # Freeze a scene-level split, stratified by known evaluation label for coverage.
        ids = {metadata(p)[0] for p in partitions["test_public", quality]}
        ordered = sorted(ids, key=lambda scene: hashlib.sha256(
            f"{b.SEED}/{category}/{quality}/{scene}".encode()).digest())
        if len(ordered) < 2:
            raise ValueError(f"{category}/{quality} needs at least two public scenes")
        n_check = max(1, min(len(ordered) - 1, round(len(ordered) * 0.3)))
        roles.update({(quality, scene): "check" if i < n_check else "development"
                      for i, scene in enumerate(ordered)})
    rows, scenes = [], defaultdict(set)
    images = Counter()
    for (split, quality), paths in partitions.items():
        for path in paths:
            scene, light = metadata(path)
            role = {"train": "train", "validation": "calibration"}.get(split)
            if role is None:
                role = roles[quality, scene]
            rel = path.relative_to(root).as_posix()
            with Image.open(path) as image:
                width, height = image.size
            # Names are local to the source split and label folder.
            scene_id = f"{category}/{split}/{quality}/{scene}"
            rows.append({"id": rel, "path": rel, "category": category, "source_split": split,
                         "role": role, "label": int(quality == "bad"), "scene": scene,
                         "scene_id": scene_id, "light": light, "original_width": width,
                         "original_height": height})
            for grouping in {(split, role, quality, light), (split, role, quality, "ALL")}:
                images[grouping] += 1
                scenes[grouping].add(scene_id)
    private = {}
    for split in ("test_private", "test_private_mixed"):
        paths = sorted((folder / split).glob("*.png"))
        private[split] = {"files": len(paths), "exists": (folder / split).is_dir()}
        for path in paths:
            scene, light = metadata(path)
            for grouping in {(split, "official_private", "unknown", light),
                             (split, "official_private", "unknown", "ALL")}:
                images[grouping] += 1
                scenes[grouping].add(scene)
    coverage = [{"source_split": s, "role": r, "label_folder": q, "light": light,
                 "images": images[s, r, q, light], "scene_ids": len(scenes[s, r, q, light])}
                for s, r, q, light in sorted(images)]
    lights = sorted({row["light"] for row in rows if row["source_split"] == "test_public"})
    availability = [{"light": light, "normal_train": images["train", "train", "good", light],
                     "normal_calibration": images["validation", "calibration", "good", light]}
                    for light in lights]
    groups = defaultdict(dict)
    for row in rows:
        if row["source_split"] != "test_public" or row["light"] == "unknown":
            continue
        lights_for_scene = groups[row["scene_id"]]
        if row["light"] in lights_for_scene:
            raise ValueError(f"Ambiguous repeated light for {row['scene_id']}")
        lights_for_scene[row["light"]] = row
    pairs = []
    for scene_id, group in sorted(groups.items()):
        if "regular" not in group:
            continue
        reference = group["regular"]
        pairs.extend({"scene_id": scene_id, "role": reference["role"], "label": reference["label"],
                      "regular_id": reference["id"], "other_id": row["id"], "light": light,
                      "basis": "same category, official public split, label folder and filename scene prefix"}
                     for light, row in sorted(group.items()) if light != "regular")
    new_directory(out)
    b.save_json(out / "manifest.json", rows)
    b.save_json(out / "coverage.json", {"category": category, "source_counts": counts,
        "expected": EXPECTED[category], "all_train_public_complete_by_count": counts == EXPECTED[category],
        "private_coverage": private, "normal_samples_by_light_suffix": availability,
        "private_label_status": "unknown; mixed is a filename suffix, not a known lighting condition",
        "independent_scene_definition": "unique filename scene prefixes within source split and label; "
                                        "physical identity across directories is not inferred",
        "role_split": "seed42 SHA256 ~30% check per category and label; all lights for a scene stay together; "
                      "both public subsets are exploratory, not final test"})
    csv_write(out / "coverage.csv", coverage, ["source_split", "role", "label_folder", "light", "images", "scene_ids"])
    csv_write(out / "pairs.csv", pairs, ["scene_id", "role", "label", "regular_id", "other_id", "light", "basis"])
    print(f"{category} scan: {counts}; pairs={len(pairs)}", flush=True)


def prepare_model(args):
    np.random.seed(b.SEED)
    torch.manual_seed(b.SEED)
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = b.PatchcoreModel(layers=b.LAYERS.copy(),
                             backbone=b.wide_resnet50_2(weights=b.WEIGHTS)).to(device)
    return model, device


def load_rows(path, category):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows or any(row["category"] != category for row in rows):
        raise ValueError("Manifest must contain rows for exactly the requested category.")
    if len(rows) != len({row["id"] for row in rows}):
        raise ValueError("Duplicate image IDs.")
    return rows


def paths_for(root, rows):
    root = root.resolve()
    paths = [(root / row["path"]).resolve() for row in rows]
    if any(not p.is_relative_to(root) or not p.is_file() for p in paths):
        raise ValueError("All image paths must identify existing files under --root.")
    return paths


def config(args, device):
    return {"category": args.category, "seed": b.SEED,
            "image_size": [b.SIZE, b.SIZE], "preprocess": "RGB, square bilinear resize, ImageNet normalization",
            "backbone": "wide_resnet50_2 IMAGENET1K_V1", "layers": b.LAYERS,
            "candidate_cap": b.MAX_CANDIDATES, "bank_cap": b.BANK_SIZE, "image_score_neighbors": 9,
            "batch": args.batch, "threads": args.threads, "device": str(device),
            "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "torchvision": b.torchvision.__version__,
            "anomalib": b.anomalib.__version__, "numpy": np.__version__, "scikit_learn": b.sklearn.__version__,
            "input_manifest_sha256": sha256(args.manifest), "source_sha256": sha256(Path(__file__))}


@torch.inference_mode()
def build(args):
    rows = load_rows(args.manifest, args.category)
    train = [r for r in rows if r["role"] == "train"]
    if not train or any(r["label"] != 0 for r in train):
        raise ValueError("Building a bank requires normal-only training entries.")
    paths = paths_for(args.root, train)
    new_directory(args.out)
    began = perf_counter()
    model, device = prepare_model(args)
    model.train()
    per_image = math.ceil(b.MAX_CANDIDATES / len(train))
    rng = torch.Generator().manual_seed(b.SEED)
    candidates = []
    for batch in b.batches(paths, args.batch, device):
        embedding = model(batch).reshape(len(batch), -1, model.embedding_store[-1].shape[-1])
        model.embedding_store.clear()
        indexes = torch.stack([torch.randperm(embedding.shape[1], generator=rng)[:per_image] for _ in batch])
        candidates.append(embedding[torch.arange(len(batch), device=device)[:, None], indexes.to(device)].flatten(0, 1))
    pool = torch.cat(candidates)
    if len(pool) > b.MAX_CANDIDATES:
        pool = pool[torch.randperm(len(pool), generator=rng)[:b.MAX_CANDIDATES].to(device)]
    if len(pool) > b.BANK_SIZE:
        model.embedding_store.append(pool)
        model.subsample_embedding((b.BANK_SIZE + 0.01) / len(pool))
    else:
        model.memory_bank = pool
    bank = args.out / "memory_bank.pt"
    torch.save(model.memory_bank.detach().cpu(), bank)
    b.save_json(args.out / "bank_info.json", {**config(args, device), "training_ids": [r["id"] for r in train],
        "bank_shape": list(model.memory_bank.shape), "candidates": len(pool), "bank_sha256": sha256(bank),
        "elapsed_seconds": perf_counter() - began,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
    print(f"{args.category}: bank {tuple(model.memory_bank.shape)}, train={len(train)}", flush=True)


def mask_counts(root, row):
    if row["label"] == 0:
        return 0, 0
    if row["source_split"] != "test_public":
        return None, None
    path = root / row["path"]
    mask_path = path.parent.parent / "ground_truth/bad" / (path.stem + "_mask.png")
    with Image.open(mask_path) as image:
        if image.size != (row["original_width"], row["original_height"]):
            raise ValueError(f"Mask geometry differs from image: {mask_path}")
        mask = image.convert("L")
        return sum(mask.histogram()[1:]), sum(mask.resize((b.SIZE, b.SIZE), Image.Resampling.NEAREST).histogram()[1:])


def score_summary(rows):
    calibration = np.array([r["raw_score"] for r in rows if r["role"] == "calibration"], dtype=np.float64)
    if len(calibration) < 2 or any(r["label"] != 0 for r in rows if r["role"] == "calibration"):
        raise ValueError("A0 requires at least two normal-only calibration images")
    threshold = float(calibration.mean() + 3 * calibration.std(ddof=0))
    reporting = {}
    for role in ("development", "check", "all_public_exploratory"):
        subset = [r for r in rows if r["role"] in ("development", "check") and
                  (r["role"] == role or role == "all_public_exploratory")]
        if subset:
            actions = [{"label": r["label"], "score": r["raw_score"], "predicted": int(r["raw_score"] > threshold)}
                       for r in subset]
            by_light = {light: b.image_metrics([a for r, a in zip(subset, actions, strict=True) if r["light"] == light])
                        for light in sorted({r["light"] for r in subset})}
            reporting[role] = {"image": b.image_metrics(actions), "by_light": by_light}
    return {"normal_calibration_n": len(calibration), "threshold": threshold, "reports": reporting}


@torch.inference_mode()
def export(args):
    manifest = load_rows(args.manifest, args.category)
    feature_roles = set(args.features)
    rows = [dict(r) for r in manifest if r["role"] in EVAL_ROLES or r["role"] in feature_roles]
    score_paths = paths_for(args.root, rows)
    new_directory(args.out)
    began = perf_counter()
    model, device = prepare_model(args)
    bank = torch.load(args.bank, map_location="cpu", weights_only=True)
    if bank.ndim != 2 or bank.dtype != torch.float32 or bank.shape[1] != 1536 or not (9 <= len(bank) <= b.BANK_SIZE):
        raise ValueError("Invalid float32 PatchCore bank shape for this configuration.")
    if not torch.isfinite(bank).all():
        raise ValueError("Non-finite values in the loaded bank.")
    model.memory_bank = bank.to(device)
    model.eval()
    captured = []
    hook = model.anomaly_map_generator.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0].detach()))
    first_reference = None
    chunks = []
    try:
        for start in range(0, len(rows), args.shard):
            part = rows[start:start + args.shard]
            grids = np.empty((len(part), b.SIZE // 8, b.SIZE // 8), dtype=np.float32)
            feature_count = sum(r["role"] in feature_roles for r in part)
            vectors = np.empty((feature_count, 1536, b.SIZE // 8, b.SIZE // 8), dtype=np.float32)
            offset, feature_offset = 0, 0
            distance_name = f"distances_{start // args.shard:03d}.npy"
            feature_name = f"features_{start // args.shard:03d}.npy"
            for batch in b.batches(score_paths[start:start + len(part)], args.batch, device):
                subset = part[offset:offset+len(batch)]
                if first_reference is None:
                    first_reference = model(batch).pred_score.cpu()
                    captured.clear()
                # Same model steps as Anomalib inference. The upstream forward hook provides
                # the distance tensor before the heatmap generator changes its resolution.
                feature_capture = []
                original = model.generate_embedding
                def record_embedding(values):
                    tensor = original(values)
                    feature_capture.append(tensor)
                    return tensor
                capture_features = any(r["role"] in feature_roles for r in subset)
                if capture_features:
                    model.generate_embedding = record_embedding
                try:
                    score = model(batch).pred_score.cpu()
                finally:
                    if capture_features:
                        del model.generate_embedding
                if first_reference is not None and start == 0 and offset == 0:
                    torch.testing.assert_close(score, first_reference, rtol=0, atol=1e-6)
                raw_grid, = captured
                captured.clear()
                grids[offset:offset+len(batch)] = raw_grid[:, 0].cpu().numpy()
                if capture_features:
                    feature_grid, = feature_capture
                    feature_grid = feature_grid.cpu().numpy()
                for index, (row, value) in enumerate(zip(subset, score.tolist(), strict=True)):
                    row.update(raw_score=value, distance_file=distance_name, distance_index=offset+index,
                               patch_height=grids.shape[1], patch_width=grids.shape[2],
                               feature_file=None, feature_index=None)
                    if row["role"] in feature_roles:
                        vectors[feature_offset] = feature_grid[index]
                        row.update(feature_file=feature_name, feature_index=feature_offset)
                        feature_offset += 1
                    if row["role"] in ("development", "check"):
                        native, resized = mask_counts(args.root, row)
                        row.update(mask_native_pixels=native, mask_256_pixels=resized,
                                   mask_lost=bool(native and resized == 0))
                offset += len(batch)
            if not np.isfinite(grids).all() or not np.isfinite(vectors).all() or any(not math.isfinite(r["raw_score"]) for r in part):
                raise ValueError("Non-finite inference output.")
            distance_path = args.out / distance_name
            np.save(distance_path, grids, allow_pickle=False)
            chunks.append({"path": distance_name, "sha256": sha256(distance_path), "shape": list(grids.shape),
                           "dtype": str(grids.dtype), "kind": "raw_nearest_distance"})
            if feature_count:
                feature_path = args.out / feature_name
                np.save(feature_path, vectors, allow_pickle=False)
                chunks.append({"path": feature_name, "sha256": sha256(feature_path), "shape": list(vectors.shape),
                               "dtype": str(vectors.dtype), "kind": "raw_patch_embedding"})
            print(f"{args.category} exported {start+len(part)}/{len(rows)}", flush=True)
    finally:
        hook.remove()
    same = torch.equal(torch.load(args.bank, map_location="cpu", weights_only=True), model.memory_bank.cpu())
    if not same:
        raise ValueError("The loaded bank changed during inference.")
    combined = {r["id"]: r for r in rows}
    b.save_json(args.out / "manifest.json", [combined.get(r["id"], {**r, "feature_file": None, "feature_index": None})
                                           for r in manifest])
    b.save_json(args.out / "file_index.json", chunks)
    b.save_json(args.out / "a0_metrics.json", score_summary(rows))
    b.save_json(args.out / "export_info.json", {**config(args, device), "bank_sha256": sha256(args.bank),
        "bank_shape": list(bank.shape), "feature_roles": sorted(feature_roles), "exported": len(rows),
        "first_batch_uninstrumented_score_check_max_abs_error": float((first_reference -
            torch.tensor([r["raw_score"] for r in rows[:len(first_reference)]])).abs().max()),
        "bank_unchanged": same, "elapsed_seconds": perf_counter() - began,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("scan", "build", "export"):
        command = sub.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--category", choices=CATEGORIES, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "scan":
            command.add_argument("--require-complete", action="store_true")
        else:
            command.add_argument("--manifest", type=Path, required=True)
            command.add_argument("--batch", type=int, default=8)
            command.add_argument("--threads", type=int, default=6)
            command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        if name == "export":
            command.add_argument("--bank", type=Path, required=True)
            command.add_argument("--shard", type=int, default=16)
            command.add_argument("--features", choices=ROLES, nargs="*", default=[])
    args = parser.parse_args()
    if any(getattr(args, name, 1) < 1 for name in ("batch", "threads", "shard")):
        parser.error("batch, threads and shard must be positive")
    if args.action == "scan":
        scan(args.root, args.category, args.out, args.require_complete)
    elif args.action == "build":
        build(args)
    else:
        export(args)


if __name__ == "__main__":
    main()
