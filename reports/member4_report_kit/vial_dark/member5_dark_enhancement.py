"""Fixed-bank vial dark-image experiment. Use --reference-only to audit cached A."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from collections import defaultdict
from pathlib import Path
import platform
import time
import zipfile

import numpy as np

THRESHOLD = 2.2415344715118404
GAMMA = .7
METHODS = ("A", "B", "C", "D")
PRIORITY = {
    "good/000_underexposed.png", "good/004_underexposed.png",
    "bad/002_underexposed.png", "bad/005_underexposed.png",
    "bad/009_underexposed.png", "bad/011_underexposed.png",
}
BOUNDARY = "vial/test_public/bad/014_shift_2.png"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_reference(handoff, cache):
    with zipfile.ZipFile(handoff) as archive:
        frozen = json.loads(archive.read("results/frozen_config.json"))
        old = list(csv.DictReader(io.StringIO(
            archive.read("results/image_results.csv").decode("utf-8-sig")
        )))
    if frozen["initial_threshold"] != THRESHOLD or digest(cache) != frozen["input_zip_sha256"]:
        raise ValueError("Prior frozen config does not match the source cache.")
    with zipfile.ZipFile(cache) as archive:
        manifest = json.loads(archive.read("vial/export/manifest.json"))
        export = json.loads(archive.read("vial/export/export_info.json"))
    refs = {}
    scenes = {}
    for row in manifest:
        if row["role"] not in {"development", "check"}:
            continue
        sample = row["id"]
        if sample in refs or scenes.setdefault(row["scene_id"], row["role"]) != row["role"]:
            raise ValueError("Duplicate sample or a scene crosses the split.")
        value = row["raw_score"]
        if not math.isfinite(value) or row["label"] not in (0, 1):
            raise ValueError(f"Invalid score or label: {sample}")
        refs[sample] = {
            "sample_id": sample, "scene_id": row["scene_id"], "split": row["role"],
            "light": row["light"], "label": row["label"], "A_score": value,
            "A_alarm": int(value > THRESHOLD),
        }
    if len(refs) != 140 or len(old) != 140 or {r["id"] for r in old} != refs.keys():
        raise ValueError("Expected identical 140 sample IDs.")
    for row in old:
        ref = refs[row["id"]]
        if (ref["A_score"], ref["A_alarm"], ref["label"], ref["split"], ref["light"], ref["scene_id"]) != (
            float(row["raw_score"]), int(row["C0"] == "True"), int(row["label"]),
            row["role"], row["light"], row["scene_id"],
        ):
            raise ValueError(f"Prior score, alarm or metadata mismatch: {row['id']}")
    if refs[BOUNDARY]["A_score"] != math.nextafter(THRESHOLD, math.inf):
        raise ValueError("Frozen threshold boundary does not match.")
    batches = defaultdict(list)
    for row in manifest:
        batches[row["distance_file"], row["distance_index"] // export["batch"]].append(row)
    export["evaluation_batches"] = [
        [row["id"] for row in sorted(batch, key=lambda r: r["distance_index"])]
        for batch in batches.values() if any(row["id"] in refs for row in batch)
    ]
    return list(refs.values()), export


def change(original, current, label):
    if original == current:
        return ""
    if current:
        return "recovered_TP" if label else "new_FP"
    return "new_FN" if label else "removed_FP"


def aggregate(rows, methods):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], "all"].append(row)
        groups[row["split"], row["light"]].append(row)
    results = []
    for (split, light), group in sorted(groups.items()):
        for method in methods:
            tp = sum(r["label"] and r[f"{method}_alarm"] for r in group)
            fp = sum(not r["label"] and r[f"{method}_alarm"] for r in group)
            positives = sum(r["label"] for r in group)
            flags = {}
            for kind in ("removed_FP", "recovered_TP", "new_FP", "new_FN"):
                selected = [r for r in group if r.get(f"{method}_change") == kind]
                flags[kind] = len(selected)
                flags[kind + "_scenes"] = len({r["scene_id"] for r in selected})
            results.append({
                "split": split, "light": light, "method": method, "n_images": len(group),
                "n_scenes": len({r["scene_id"] for r in group}),
                "TP": tp, "FP": fp, "TN": len(group)-positives-fp, "FN": positives-tp,
                "recall": tp/positives if positives else None,
                "FP_scenes": len({r["scene_id"] for r in group if not r["label"] and r[f"{method}_alarm"]}),
                **flags,
            })
    return results


def gamma_rgb(rgb):
    return np.power(rgb, GAMMA)


def group_images(rgb, light, enhance):
    zero = enhance(rgb)
    if light == "underexposed":
        return {"A": rgb, "B": gamma_rgb(rgb), "C": zero, "D": zero}
    return {"A": rgb, "B": rgb, "C": rgb, "D": zero}


def load_engines(args, exported):
    import importlib.metadata as metadata
    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

    if metadata.version("anomalib") != exported["anomalib"]:
        raise ValueError(f"Use the original Anomalib version {exported['anomalib']}.")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    spec = importlib.util.spec_from_file_location("official_zero_dce", args.zero_dce_model)
    if spec is None or spec.loader is None:
        raise ValueError("Provide Zero-DCE's official model.py.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    enhancer = module.enhance_net_nopool().to(device).eval()
    enhancer.load_state_dict(torch.load(args.zero_dce_weights, map_location=device, weights_only=True))
    weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1
    model = PatchcoreModel(
        layers=exported["layers"], backbone=wide_resnet50_2(weights=weights),
        num_neighbors=exported["image_score_neighbors"],
    ).to(device).eval()
    bank = torch.load(args.bank, map_location=device, weights_only=True)
    if (not isinstance(bank, torch.Tensor) or bank.dtype != torch.float32
            or list(bank.shape) != exported["bank_shape"] or not torch.isfinite(bank).all()):
        raise ValueError("Expected original memory-bank tensor with the source bank shape.")
    bank_digest = digest(args.bank)
    tensor_digest = hashlib.sha256(bank.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    if exported["bank_sha256"] != bank_digest:
        raise ValueError("Bank checksum differs from v4 export; confirm source and hash convention.")
    model.memory_bank = bank
    mean = torch.tensor(weights.transforms().mean, device=device)[None, :, None, None]
    std = torch.tensor(weights.transforms().std, device=device)[None, :, None, None]

    @torch.inference_mode()
    def enhance(rgb):
        data = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        _, enhanced, _ = enhancer(data)
        return enhanced.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()

    @torch.inference_mode()
    def score(images):
        data = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        data = data.contiguous().to(device)
        output = model((data-mean)/std)
        values = output.pred_score.flatten().cpu().tolist()
        maps = output.anomaly_map[:, 0].cpu().numpy()
        if not np.isfinite(values).all() or not np.isfinite(maps).all():
            raise ValueError("Non-finite detector output.")
        return list(zip(values, maps, strict=True))

    return enhance, score, {
        "bank_file_sha256": bank_digest, "bank_tensor_sha256": tensor_digest,
        "zero_dce_model_sha256": digest(args.zero_dce_model),
        "zero_dce_weights_sha256": digest(args.zero_dce_weights),
        "versions": {pkg: metadata.version(pkg) for pkg in ("torch", "torchvision", "anomalib", "numpy", "Pillow")},
    }


def read_rgb(root, sample):
    from PIL import Image
    with Image.open(root / sample) as image:
        return np.asarray(image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR),
                          dtype=np.float32) * np.float32(1.0 / 255)


def verify_original(ref, value, atol):
    alarm = int(value > THRESHOLD)
    if not math.isclose(value, ref["A_score"], abs_tol=atol, rel_tol=0.) or alarm != ref["A_alarm"]:
        raise ValueError(
            f"A alignment failed: {ref['sample_id']} cached={ref['A_score']!r}, "
            f"rerun={value!r}, alarm={alarm}, prior alarm={ref['A_alarm']}"
        )
    return alarm


def run_full(args, refs, exported):
    reference = {r["sample_id"]: r for r in refs}
    batches = exported["evaluation_batches"]
    for sample in {sample for batch in batches for sample in batch}:
        if not (args.images / sample).is_file():
            raise FileNotFoundError(args.images / sample)
    enhance, score, info = load_engines(args, exported)
    # Reproduce original batch membership. Validate priority batches first.
    focus = {BOUNDARY, *(r["sample_id"] for r in refs if priority(r))}
    batches = sorted(batches, key=lambda batch: not focus.intersection(batch))
    original = {}
    for batch in batches:
        scores = score([read_rgb(args.images, sample) for sample in batch])
        for sample, pair in zip(batch, scores, strict=True):
            if sample in reference:
                verify_original(reference[sample], pair[0], args.atol)
                original[sample] = pair

    result, gallery, alignment = [], [], []
    for batch in batches:
        images = [read_rgb(args.images, sample) for sample in batch]
        variants = [
            group_images(rgb, reference[sample]["light"], enhance) if sample in reference
            else {method: rgb for method in METHODS}
            for sample, rgb in zip(batch, images, strict=True)
        ]
        scores_b = score([item["B"] for item in variants])
        scores_c = score([item["C"] for item in variants])
        scores_d = score([item["D"] for item in variants])
        for i, sample in enumerate(batch):
            if sample not in reference:
                continue
            ref = reference[sample]
            a_score, a_map = original[sample]
            a_alarm = int(a_score > THRESHOLD)
            scores = {"A": (a_score, a_map), "D": scores_d[i]}
            if ref["light"] == "underexposed":
                scores.update(B=scores_b[i], C=scores_c[i])
            else:
                scores.update(B=scores["A"], C=scores["A"])
            row = ref.copy()
            alignment.append({"sample_id": sample, "cached_score": ref["A_score"],
                              "rerun_score": a_score, "difference": a_score-ref["A_score"], "alarm": a_alarm})
            for method, (value, _) in scores.items():
                alarm = int(value > THRESHOLD)
                row.update({f"{method}_score": value, f"{method}_alarm": alarm})
                if method != "A":
                    row[f"{method}_change"] = change(a_alarm, alarm, ref["label"])
            result.append(row)
            if row["split"] == "check" and (priority(row) or "/bad/011_" in sample):
                gallery.append((row, variants[i], {k: v[1] for k, v in scores.items()}))
    return result, gallery, alignment, info


def priority(row):
    return row["split"] == "check" and row["sample_id"].removeprefix("vial/test_public/") in PRIORITY


def case_page(path, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    low = min(float(m.min()) for _, _, maps in cases for m in maps.values())
    high = max(float(m.max()) for _, _, maps in cases for m in maps.values())
    fig, axes = plt.subplots(len(cases), 8, figsize=(14, len(cases)*1.45), squeeze=False,
                             layout="constrained")
    for i, (row, views, maps) in enumerate(cases):
        for j, method in enumerate(METHODS):
            image_ax, map_ax = axes[i,2*j:2*j+2]
            image_ax.imshow(views[method])
            marker = map_ax.imshow(maps[method], cmap="magma", vmin=low, vmax=high)
            if i == 0:
                image_ax.set_title(f"{method} image")
                map_ax.set_title(f"{method} heatmap")
            for ax in (image_ax, map_ax):
                ax.set_xticks([])
                ax.set_yticks([])
            if j == 0:
                image_ax.set_ylabel(row["sample_id"].removeprefix("vial/test_public/"),
                                    rotation=0, ha="right", va="center", fontsize=6)
    fig.colorbar(marker, ax=axes.ravel().tolist(), shrink=.65, label="PatchCore map score")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def pair_comparisons(rows):
    result = []
    for baseline, candidate in (("A","C"),("B","C"),("C","D")):
        for row in rows:
            before = row[f"{baseline}_alarm"]
            after = row[f"{candidate}_alarm"]
            if before != after:
                result.append({k: row[k] for k in ("sample_id","scene_id","split","light","label")} | {
                    "comparison": f"{baseline}_to_{candidate}",
                    "before_score": row[f"{baseline}_score"], "after_score": row[f"{candidate}_score"],
                    "before_alarm": before, "after_alarm": after, "change": change(before,after,row["label"]),
                })
    return result


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-only", action="store_true")
    for name in ("images", "bank", "zero-dce-model", "zero-dce-weights"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0 or args.threads < 1:
        parser.error("Use a finite nonnegative tolerance and positive thread count.")
    if not args.reference_only and any(x is None for x in (
        args.images, args.bank, args.zero_dce_model, args.zero_dce_weights
    )):
        parser.error("Full mode requires --images, --bank, --zero-dce-model and --zero-dce-weights.")
    started = time.perf_counter()
    refs, exported = load_reference(args.handoff, args.cache)
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        "entrypoint_sha256": digest(Path(__file__)),
        "handoff_sha256": digest(args.handoff), "cache_sha256": digest(args.cache),
        "threshold": THRESHOLD, "threshold_hex": THRESHOLD.hex(), "comparison": "strict >",
        "gamma": GAMMA, "zero_dce": "https://github.com/Li-Chongyi/Zero-DCE, Epoch99.pth",
        "input_policy": "RGB bilinear 256x256; enhancement before ImageNet normalization",
        "routing": "B/C use existing underexposed metadata; identity outside that group",
        "mode": "cached_A_only" if args.reference_only else "full_A_through_D",
        "device": args.device, "python": platform.python_version(), "A_max_abs_tolerance": args.atol,
    }
    if args.reference_only:
        rows = refs
        summary = aggregate(rows, ("A",))
    else:
        rows, gallery, alignment, versions = run_full(args, refs, exported)
        config.update(versions)
        summary = aggregate(rows, METHODS)
        write_csv(args.out / "A_alignment.csv", alignment)
        write_csv(args.out / "pairwise_changes.csv", pair_comparisons(rows), (
            "sample_id","scene_id","split","light","label","comparison","before_score",
            "after_score","before_alarm","after_alarm","change",
        ))
        case_page(args.out / "case_page.png", gallery)
    write_csv(args.out / "per_image.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    focus = [r for r in rows if priority(r)]
    if len(focus) != 6:
        raise ValueError("Priority sample list is incomplete.")
    write_csv(args.out / "six_priority_samples.csv", focus)
    config["elapsed_seconds"] = time.perf_counter()-started
    (args.out / "run.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    print(f"{config['mode']}: {len(rows)} rows, {len(focus)} priority rows, {config['elapsed_seconds']:.3f}s")


if __name__ == "__main__":
    main()
