"""Find same-object regular-light detections that are lost in underexposure."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import zipfile

VIAL_PRIOR_THRESHOLD = 2.2415344715118404


def read_category(archive, category):
    base = f"{category}/export/"
    manifest = json.loads(archive.read(base + "manifest.json"))
    metrics = json.loads(archive.read(base + "a0_metrics.json"))
    export = json.loads(archive.read(base + "export_info.json"))
    return manifest, metrics["threshold"], export


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def screen(rows, threshold, category, setting):
    by_scene = defaultdict(dict)
    for row in rows:
        if row["role"] != "development":
            continue
        assert row["light"] not in by_scene[row["scene_id"]]
        by_scene[row["scene_id"]][row["light"]] = row
    result = []
    for scene, views in sorted(by_scene.items()):
        if "regular" not in views or "underexposed" not in views:
            continue
        regular, dark = views["regular"], views["underexposed"]
        assert regular["label"] == dark["label"]
        normal_alarm = regular["raw_score"] > threshold
        dark_alarm = dark["raw_score"] > threshold
        result.append({"category": category, "setting": setting, "scene_id": scene, "label": dark["label"],
                       "regular_sample": regular["id"], "dark_sample": dark["id"],
                       "regular_score": regular["raw_score"], "dark_score": dark["raw_score"],
                       "regular_alarm": int(normal_alarm), "dark_alarm": int(dark_alarm),
                       "regular_hit_dark_miss": int(dark["label"] and normal_alarm and not dark_alarm),
                       "threshold": threshold})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows, summary = [], []
    with zipfile.ZipFile(args.cache) as archive:
        for category in ("vial", "can", "sheet_metal"):
            manifest, threshold, export = read_category(archive, category)
            settings = {"member3_A0": threshold}
            if category == "vial":
                settings["member5_previous"] = VIAL_PRIOR_THRESHOLD
            for setting, cutoff in settings.items():
                rows = screen(manifest, cutoff, category, setting)
                all_rows.extend(rows)
                bad = [r for r in rows if r["label"]]
                good = [r for r in rows if not r["label"]]
                summary.append({"category": category, "setting": setting, "threshold": cutoff,
                                "paired_defect_objects": len(bad), "paired_normal_objects": len(good),
                                "dark_FN": sum(not r["dark_alarm"] for r in bad),
                                "regular_hit_dark_miss": sum(r["regular_hit_dark_miss"] for r in bad),
                                "both_miss": sum(not r["regular_alarm"] and not r["dark_alarm"] for r in bad),
                                "dark_FP": sum(r["dark_alarm"] for r in good),
                                "fixed_bank_sha256": export["bank_sha256"]})
    write_rows(args.out / "development_screen_summary.csv", summary)
    write_rows(args.out / "development_paired_objects.csv", all_rows)
    stamp = {"cache_sha256": hashlib.sha256(args.cache.read_bytes()).hexdigest(),
             "design": "existing development split only, physical scene IDs, regular vs underexposed"}
    (args.out / "screen_provenance.json").write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
