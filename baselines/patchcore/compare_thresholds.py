"""Compare A0 and A1 on the same cached PatchCore scores."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev

ROLES = ("calibration", "development", "check")


def read_groups(path):
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "group_id"}.issubset(reader.fieldnames or ()):
            raise ValueError("Group table needs id and group_id columns.")
        for row in reader:
            key = row["id"].strip()
            if not key or key in groups:
                raise ValueError(f"Missing or duplicate ID in group table: {key!r}")
            groups[key] = row["group_id"].strip()
    return groups


def summarize(rows, field):
    normal = sum(row["label"] == 0 for row in rows)
    bad = len(rows) - normal
    fp = sum(row["label"] == 0 and row[field] == 1 for row in rows)
    tp = sum(row["label"] == 1 and row[field] == 1 for row in rows)
    return {"fp": fp, "normal": normal, "tp": tp, "anomalous": bad, "fn": bad - tp,
            "fpr": fp / normal if normal else None, "recall": tp / bad if bad else None}


def compare(records, groups, min_calibration):
    rows = [r for r in records if r["role"] in ROLES]
    normals = [r for r in rows if r["role"] == "calibration"]
    if len({r["category"] for r in rows}) != 1 or len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Use one category at a time with unique IDs.")
    if len(normals) < 2 or any(r["label"] != 0 for r in normals):
        raise ValueError("A0/A1 require an independent normal-only calibration set.")
    if any(r["label"] not in (0, 1) or not isfinite(r["raw_score"]) for r in rows):
        raise ValueError("Every row needs a binary label and finite raw score.")
    if min_calibration < 2:
        raise ValueError("A group needs at least two normal scores.")
    test_roles = defaultdict(set)
    for r in rows:
        test_roles[r["scene_id"]].add(r["role"])
    if any(len(v) > 1 for v in test_roles.values()):
        raise ValueError("A scene spans more than one role.")
    for r in rows:
        if r["role"] == "calibration" and r["source_split"] != "validation":
            raise ValueError("Real calibration rows must come from the validation source split.")
    scores = [r["raw_score"] for r in normals]
    pooled = mean(scores) + 3 * pstdev(scores)
    calibration_by_group = defaultdict(list)
    for row in normals:
        group = groups.get(row["id"], "")
        if group:
            calibration_by_group[group].append(row["raw_score"])
    known_groups = sorted({groups.get(r["id"], "") for r in rows} - {""})
    table = {}
    for group in known_groups:
        values = calibration_by_group[group]
        enough = len(values) >= min_calibration
        table[group] = {"normal_calibration_n": len(values),
                        "threshold": mean(values) + 3 * pstdev(values) if enough else pooled,
                        "source": "group_calibration" if enough else "fallback_A0"}
    decisions = []
    empty_group = {"normal_calibration_n": 0, "threshold": pooled, "source": "fallback_missing_group"}
    for r in rows:
        if r["role"] == "calibration":
            continue
        group = groups.get(r["id"], "")
        rule = table.get(group, empty_group)
        value = r["raw_score"]
        decisions.append({**r, "group_id": group or None, "threshold_A0": pooled,
                          "threshold_A1": rule["threshold"], "threshold_source_A1": rule["source"],
                          "alarm_A0": int(value > pooled), "alarm_A1": int(value > rule["threshold"])})
    report = {}
    for role in ("development", "check"):
        subset = [r for r in decisions if r["role"] == role]
        if not subset:
            continue
        def pair(items):
            return {method: summarize(items, f"alarm_{method}") for method in ("A0", "A1")}
        report[role] = {
            "all": pair(subset),
            "by_light": {light: pair([r for r in subset if r["light"] == light])
                         for light in sorted({r["light"] for r in subset})},
            "by_group": {group: pair([r for r in subset if (r["group_id"] or "(missing)") == group])
                         for group in sorted({r["group_id"] or "(missing)" for r in subset})},
            "normal_false_alarms_removed": sum(r["label"] == 0 and r["alarm_A0"] > r["alarm_A1"] for r in subset),
            "normal_false_alarms_added": sum(r["label"] == 0 and r["alarm_A0"] < r["alarm_A1"] for r in subset),
            "defect_alarms_lost": sum(r["label"] == 1 and r["alarm_A0"] > r["alarm_A1"] for r in subset),
            "defect_alarms_recovered": sum(r["label"] == 1 and r["alarm_A0"] < r["alarm_A1"] for r in subset),
            "threshold_source_counts": dict(Counter(r["threshold_source_A1"] for r in subset)),
        }
    counts = Counter(r["threshold_source_A1"] for r in decisions)
    return {"status": "evaluated" if counts["group_calibration"] else "blocked_all_fallback",
            "minimum_normal_calibration_per_group": min_calibration, "pooled_normal_calibration_n": len(scores),
            "pooled_threshold": pooled, "groups": table, "reports": report,
            "unmatched_input_group_ids": sorted(set(groups) - {r["id"] for r in records})}, decisions


def self_test():
    rows = [{"id": str(i), "scene_id": str(i), "category": "vial", "light": "regular",
             "source_split": "validation", "role": "calibration", "raw_score": value, "label": 0}
            for i, value in enumerate([1., 1., 4., 4.])]
    rows.extend({"id": key, "scene_id": key, "category": "vial", "light": "shift_1",
                 "source_split": "test_public", "role": "check", "raw_score": score, "label": label}
                for key, score, label in [("n", 2., 0), ("b", 4.5, 1), ("unknown", 3., 0)])
    report, decisions = compare(rows, {"0": "dark", "1": "dark", "2": "bright", "3": "bright",
                                     "n": "dark", "b": "bright"}, 2)
    assert report["status"] == "evaluated"
    assert [r["alarm_A1"] for r in decisions] == [1, 1, 0]
    assert report["reports"]["check"]["defect_alarms_recovered"] == 1
    assert decisions[-1]["threshold_source_A1"] == "fallback_missing_group"
    assert compare(rows, {}, 2)[0]["status"] == "blocked_all_fallback"
    print("A0/A1 synthetic self-test passed (no real group results).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--min-calibration", type=int, default=5)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not all((args.manifest, args.groups, args.out)):
        parser.error("--manifest, --groups and --out are required unless running --self-test")
    records = json.loads(args.manifest.read_text(encoding="utf-8"))
    result, decisions = compare(records, read_groups(args.groups), args.min_calibration)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("a0_a1.json", result), ("decisions.json", decisions)):
        (args.out / name).write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    print(result["status"])


if __name__ == "__main__":
    main()
