"""Validate fixed paired-RoI evidence without CUDA or ML dependencies."""
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/motor_hard_negative_20261206"
RESULTS = ROOT / "reports/motor_hard_negative_20261206"
ARMS = ("original", "random", "hard")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0


class HardNegativeHandoffTests(unittest.TestCase):
    def test_received_code_and_fold_isolation(self):
        protocol = load(CODE / "protocol_frozen.json")
        for filename, key in (("compare_roi.py", "source_sha256"), ("detector_run.py", "detector_source_sha256")):
            self.assertEqual(hashlib.sha256((CODE / filename).read_bytes()).hexdigest(), protocol[key])
        for fold in range(3):
            rows = load(CODE / f"fold{fold}.json")
            self.assertEqual(Counter(r["split"] for r in rows), {"fit": 320, "val": 80, "held": 200})
            self.assertTrue(all(r["role"] == "train" for r in rows))
            groups = {name: {r["object_name"] for r in rows if r["split"] == name} for name in ("fit", "val", "held")}
            self.assertEqual([len(groups[k]) for k in ("fit", "val", "held")], [32, 8, 20])
            self.assertFalse(groups["fit"] & groups["val"] or groups["fit"] & groups["held"] or groups["val"] & groups["held"])

    def test_reproduction_and_matched_training_conditions(self):
        for fold in range(3):
            directory = RESULTS / f"roi_fold{fold}"
            for role in ("validation", "held"):
                self.assertTrue(load(directory / f"original_{role}_reproduction.json")["exact_all_scores_boxes_ious_match"])
            audit = load(directory / "paired_training_audit.json")
            self.assertTrue(audit["original_reproduced_before_tuning"])
            self.assertTrue(audit["non_cls_parameters_and_all_buffers_unchanged"])
            self.assertEqual(audit["held_images_used_in_mining_or_tuning"], 0)
            a, b = audit["fit_plans"]
            for key in ("normal_roi_count", "positive_roi_count", "positive_feature_sha256", "label_order_sha256", "optimizer_steps", "batch_order_sha256"):
                self.assertEqual(a[key], b[key])
            self.assertEqual((a["normal_roi_count"], a["optimizer_steps"]), (160, 42))
            self.assertTrue(a["head_initialized_from_original"] and b["head_initialized_from_original"])
            mining = load(directory / "mining.json")
            self.assertEqual(len(mining), 160)
            self.assertTrue(all(r["scores"][0] >= r["scores"][1] for r in mining))

    def test_thresholds_predictions_and_original_coordinate_iou(self):
        for fold in range(3):
            directory = RESULTS / f"roi_fold{fold}"
            annotation = {r["img_path"]: r for r in load(CODE / f"fold{fold}.json")}
            for arm in ARMS:
                validation = load(directory / f"{arm}_validation.json")
                self.assertEqual(len(validation["rows"]), 80)
                threshold = max(r["score"] for r in validation["rows"] if not r["label"])
                self.assertEqual(threshold, validation["threshold"])
                held = load(directory / f"{arm}_held.json")
                self.assertEqual(len(held), 200)
                for r in held:
                    self.assertEqual(r["alarm"], r["score"] > threshold)
                    overlaps = [max((iou(box, gt) for gt in annotation[r["path"]]["boxes_xyxy"]), default=0) for box in r["boxes"]]
                    for a, b in zip(overlaps, r["ious"]):
                        self.assertAlmostEqual(a, b, delta=2e-5)
                    self.assertEqual(r["localized"], any(s > threshold and u >= 0.5 for s, u in zip(r["scores"], overlaps)))

    def test_complete_counts_and_unchanged_hole_hit_set(self):
        expected = {"original": (2, 127), "random": (1, 124), "hard": (1, 125)}
        localized_sets = []
        for arm in ARMS:
            rows = [r for fold in range(3) for r in load(RESULTS / f"roi_fold{fold}/{arm}_held.json")]
            self.assertEqual(len({r["path"] for r in rows}), 600)
            self.assertEqual(Counter(r["label"] for r in rows), {0: 300, 1: 300})
            fp = sum(r["alarm"] and not r["label"] for r in rows)
            fn = sum(r["label"] and not r["alarm"] for r in rows)
            self.assertEqual((fp, fn), expected[arm])
            visible = [r for r in rows if r["object"].startswith("hole") and str(r["detectable"]).lower() == "true"]
            self.assertEqual((len(visible), sum(r["alarm"] for r in visible)), (39, 15))
            hits = {r["path"] for r in visible if r["localized"]}
            self.assertEqual(len(hits), 10)
            localized_sets.append(hits)
        self.assertEqual(localized_sets[0], localized_sets[1])
        self.assertEqual(localized_sets[1], localized_sets[2])


if __name__ == "__main__":
    unittest.main()
