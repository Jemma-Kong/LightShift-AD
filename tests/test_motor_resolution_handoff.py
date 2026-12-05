"""Validate published resolution evidence without requiring a GPU or ML libraries."""
import csv
import hashlib
import json
import math
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/motor_resolution_20261205"
RESULTS = ROOT / "reports/motor_resolution_20261205"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def balanced_accuracy(labels, scores, threshold):
    positive = [s > threshold for y, s in zip(labels, scores) if y == 1]
    negative = [s <= threshold for y, s in zip(labels, scores) if y == 0]
    return 0.5 * (sum(positive) / len(positive) + sum(negative) / len(negative))


class TestMotorResolutionHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.annotations = json.loads((CODE / "开发标注.json").read_text(encoding="utf-8"))
        cls.rows = [r for r in cls.annotations if r["role"] == "train"]
        cls.protocol = json.loads((CODE / "protocol_frozen.json").read_text(encoding="utf-8"))

    def test_development_split_and_exact_source(self):
        self.assertEqual(Counter(r["role"] for r in self.annotations), {"train": 600, "validation": 200})
        self.assertEqual(len({r["object_name"] for r in self.rows}), 60)
        for name in ("experiment.py", "models.py"):
            path = ROOT / "experiments/motor_unsup_20261205" / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), self.protocol["source_artifact_sha256"][name])
        self.assertEqual(hashlib.sha256((CODE / "run_resolution.py").read_bytes()).hexdigest(), self.protocol["received_runner_sha256"])
        self.assertEqual(hashlib.sha256((CODE / "开发标注.json").read_bytes()).hexdigest(), self.protocol["annotation_sha256"])

    def test_six_folds_have_no_within_fold_specimen_leakage(self):
        expected_paths = {r["img_path"] for r in self.rows}
        for size in (224, 448):
            seen = set()
            for fold in range(3):
                folder = RESULTS / f"dev_{size}_fold{fold}"
                metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
                plan = self.protocol["fold_plans"][fold]
                groups = {}
                for role, count in (("train", 32), ("validation", 8), ("held", 20)):
                    indices = metadata[role + "_rows"]
                    self.assertEqual(indices, plan[role + "_rows"])
                    groups[role] = {self.rows[i]["object_name"] for i in indices}
                    self.assertEqual(len(groups[role]), count)
                self.assertFalse(groups["train"] & groups["validation"])
                self.assertFalse(groups["train"] & groups["held"])
                self.assertFalse(groups["validation"] & groups["held"])
                predictions = read_csv(folder / "held_predictions.csv")
                self.assertEqual(len(predictions), 200)
                paths = {r["img_path"] for r in predictions}
                self.assertFalse(seen & paths)
                self.assertEqual(paths, {self.rows[i]["img_path"] for i in metadata["held_rows"]})
                seen |= paths
                audit = json.loads((folder / "access_audit.json").read_text(encoding="utf-8"))
                self.assertEqual(audit["original_validation_or_test_image_reads"], 0)
                self.assertEqual(audit["outer_held_feature_reads_during_fit"], 0)
            self.assertEqual(seen, expected_paths)

    def test_inner_validation_thresholds_and_decisions(self):
        for size in (224, 448):
            for fold in range(3):
                folder = RESULTS / f"dev_{size}_fold{fold}"
                validation = read_csv(folder / "validation_predictions.csv")
                self.assertEqual(len(validation), 80)
                labels = [int(r["image_anomaly"]) for r in validation]
                scores = [float(r["score"]) for r in validation]
                values = sorted(set(scores))
                candidates = [math.nextafter(values[0], -math.inf), values[-1], 0.5]
                candidates.extend((a + b) / 2 for a, b in zip(values, values[1:]))
                chosen = max(candidates, key=lambda t: (balanced_accuracy(labels, scores, t), -abs(t - 0.5)))
                frozen = json.loads((folder / "threshold_frozen_before_held.json").read_text(encoding="utf-8"))["threshold"]
                self.assertAlmostEqual(chosen, frozen, places=12)
                for row in validation + read_csv(folder / "held_predictions.csv"):
                    self.assertEqual(float(row["threshold"]), frozen)
                    self.assertEqual(int(row["predicted"]), int(float(row["score"]) > frozen))

    def test_paired_counts_and_all_reported_failures(self):
        pairs = read_csv(RESULTS / "analysis/all_paired_predictions.csv")
        self.assertEqual(len(pairs), 600)
        self.assertEqual(Counter(int(r["label"]) for r in pairs), {0: 300, 1: 300})
        changes = Counter(r["change"] for r in pairs)
        self.assertEqual(changes["recovered_defect"], 6)
        self.assertEqual(changes["newly_missed_defect"], 11)
        self.assertEqual(changes["new_false_alarm"], 2)
        self.assertEqual(changes["resolved_false_alarm"], 3)
        for size, expected_fp, expected_fn in ((224, 3, 14), (448, 2, 19)):
            fp = sum(int(r["label"]) == 0 and int(r[f"predicted_{size}"]) == 1 for r in pairs)
            fn = sum(int(r["label"]) == 1 and int(r[f"predicted_{size}"]) == 0 for r in pairs)
            self.assertEqual((fp, fn), (expected_fp, expected_fn))
        self.assertEqual(sum(r["change"] == "newly_missed_defect" and r["defect_type"].startswith("hole_") for r in pairs), 10)


if __name__ == "__main__":
    unittest.main()
