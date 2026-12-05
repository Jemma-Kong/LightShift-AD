"""Check public localization evidence using only Python's standard library."""
import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/motor_localization_448"
RESULTS = ROOT / "reports/motor_localization_20261206"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0


class LocalizationHandoffTests(unittest.TestCase):
    def test_original_input_bytes_and_specimen_splits(self):
        expected = load(CODE / "received_source.json")["files"]
        for filename in ("detector_run.py", "fold0.json", "fold1.json", "fold2.json"):
            self.assertEqual(hashlib.sha256((CODE / filename).read_bytes()).hexdigest(), expected[filename])
        for fold in range(3):
            rows = load(CODE / f"fold{fold}.json")
            self.assertEqual(len(rows), 600)
            self.assertTrue(all(r["role"] == "train" for r in rows))
            self.assertEqual(Counter(r["split"] for r in rows), {"fit": 320, "val": 80, "held": 200})
            objects = {split: {r["object_name"] for r in rows if r["split"] == split} for split in ("fit", "val", "held")}
            self.assertEqual([len(objects[k]) for k in ("fit", "val", "held")], [32, 8, 20])
            self.assertFalse(objects["fit"] & objects["val"] or objects["fit"] & objects["held"] or objects["val"] & objects["held"])

    def test_validation_only_thresholds_and_box_geometry(self):
        for fold in range(3):
            directory = RESULTS / f"det_fold{fold}"
            annotation = {r["img_path"]: r for r in load(CODE / f"fold{fold}.json")}
            val = load(directory / "val.json")
            held = load(directory / "held.json")
            thresholds = load(directory / "thresholds.json")
            self.assertEqual((len(val), len(held)), (80, 200))
            for key in ("baseline", "score"):
                self.assertEqual(thresholds[key], max(r[key] for r in val if not r["label"]))
            for row in val + held:
                self.assertEqual(row["baseline"], annotation[row["path"]]["baseline"])
                self.assertEqual(row["baseline_alarm"], row["baseline"] > thresholds["baseline"])
                self.assertEqual(row["detector_alarm"], row["score"] > thresholds["score"])
                truth = annotation[row["path"]]["boxes_xyxy"]
                overlaps = [max((iou(box, gt) for gt in truth), default=0) for box in row["boxes"]]
                self.assertEqual(len(overlaps), len(row["ious"]))
                for a, b in zip(overlaps, row["ious"]):
                    self.assertAlmostEqual(a, b, delta=2e-5)
                self.assertEqual(row["localized"], any(score > thresholds["score"] and overlap >= 0.5 for score, overlap in zip(row["scores"], overlaps)))

    def test_all600_outcomes_and_hole_failures_retained(self):
        rows = [r for fold in range(3) for r in load(RESULTS / f"det_fold{fold}/held.json")]
        self.assertEqual(len({r["path"] for r in rows}), 600)
        self.assertEqual(Counter(r["label"] for r in rows), {0: 300, 1: 300})
        for model, expected in (("baseline", (2, 16)), ("detector", (2, 127))):
            fp = sum(r[model + "_alarm"] and not r["label"] for r in rows)
            fn = sum(r["label"] and not r[model + "_alarm"] for r in rows)
            self.assertEqual((fp, fn), expected)
        self.assertEqual(sum(r["label"] and not r["baseline_alarm"] and r["detector_alarm"] for r in rows), 10)
        self.assertEqual(sum(r["label"] and r["baseline_alarm"] and not r["detector_alarm"] for r in rows), 121)
        visible = [r for r in rows if r["object"].startswith("hole") and str(r["detectable"]).lower() == "true"]
        self.assertEqual((len(visible), sum(r["localized"] for r in visible)), (39, 10))
        expected = {"hole_1_003": (0, 10, 5), "hole_2_011": (10, 0, 0), "hole_2_012": (10, 0, 0), "hole_2_013": (10, 5, 5)}
        for obj, counts in expected.items():
            subset = [r for r in rows if r["object"] == obj]
            self.assertEqual(len(subset), 10)
            self.assertEqual(tuple(sum(r[key] for r in subset) for key in ("baseline_alarm", "detector_alarm", "localized")), counts)

    def test_actual_fit_access_and_frozen_parameters(self):
        for fold, images, steps in ((0, 316, 1896), (1, 318, 1908), (2, 318, 1908)):
            audit = load(RESULTS / f"det_fold{fold}/access_and_parameter_audit.json")
            self.assertEqual((audit["unique_fit_images"], audit["optimizer_steps"]), (images, steps))
            self.assertEqual(audit["fixed_epochs_completed"], 12)
            self.assertEqual(audit["original_validation_and_test_image_reads"], 0)
            self.assertEqual(audit["outer_held_or_inner_validation_image_reads_during_fit"], 0)
            self.assertTrue(audit["frozen_prefix_parameters_exactly_unchanged"])
            self.assertTrue(audit["all_BN_running_statistics_exactly_unchanged"])


if __name__ == "__main__":
    unittest.main()
