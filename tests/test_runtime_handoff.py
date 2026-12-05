"""Check immutable runtime evidence without importing GPU/ML packages."""
import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/motor_runtime_20261206"
RESULTS = ROOT / "reports/motor_runtime_20261206"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    output = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in range(i, j):
            output[order[k]] = (i + 1 + j) / 2
        i = j
    return output


class RuntimeHandoffTests(unittest.TestCase):
    def test_exact_received_and_executed_source(self):
        for name, expected in load(CODE / "execution_code_frozen.json")["source_code_sha256"].items():
            self.assertEqual(hashlib.sha256((CODE / name).read_bytes()).hexdigest(), expected)
        self.assertEqual(hashlib.sha256((CODE / "run_crops.py").read_bytes()).hexdigest(), load(CODE / "received_source.json")["files"]["run_crops.py"])
        jobs = load(RESULTS / "job_status.json")
        self.assertEqual(len(jobs), 18)
        self.assertTrue(all(j["exit_code"] == 0 for j in jobs))
        self.assertEqual({(j["fold"], j["path"], j["repeat"]) for j in jobs}, {(f, p, r) for f in range(3) for p in ("A", "B") for r in (1, 2, 3)})

    def test_real_pipeline_call_counts_and_timing_units(self):
        for job in load(RESULTS / "job_status.json"):
            directory = RESULTS / "runs" / job["name"]
            timing = load(directory / "timing.json")
            predictions = load(directory / "predictions.json")
            self.assertEqual(len(predictions), 200)
            self.assertEqual(timing["batch_size"], 1)
            self.assertEqual(timing["reference_files_read_during_worker"], 0)
            self.assertTrue(all("label" not in r and "boxes_xyxy" not in r for r in predictions))
            expected = 40 if job["path"] == "B" else 0
            self.assertEqual(timing["review_count"], expected)
            self.assertEqual(timing["detector_calls"], expected)
            self.assertEqual(timing["measured_png_opens"], 200 + expected)
            self.assertEqual(timing["crop_encoder_calls"], sum(r["crop_executed"] for r in predictions))
            self.assertAlmostEqual(timing["batch_seconds"] * timing["throughput_images_per_second"], 200)
            self.assertAlmostEqual(timing["milliseconds_per_input"], timing["batch_seconds"] * 5)
            self.assertGreaterEqual(timing["peak_allocated_bytes"], timing["current_allocated_bytes"])

    def test_pixel_score_ranking_and_frozen_alarm_rules(self):
        for job in load(RESULTS / "job_status.json"):
            directory = RESULTS / "runs" / job["name"]
            rows = load(directory / "predictions.json")
            timing = load(directory / "timing.json")
            for row in rows:
                self.assertEqual(row["initial_alarm"], int(row["initial_score"] > row["initial_threshold"]))
                expected = row["initial_alarm"]
                if job["path"] == "B" and row["review"]:
                    self.assertFalse(row["initial_alarm"])
                    expected = int((row["crop_score"] or 0) > timing["crop_threshold"])
                self.assertEqual(row["final_alarm"], expected)
            if job["path"] == "B":
                released = [r for r in rows if not r["initial_alarm"]]
                sr = ranks([r["initial_score"] for r in released])
                dr = ranks([-r["center_brightness"] for r in released])
                priority = {r["path"]: 0.75 * a + 0.25 * b for r, a, b in zip(released, sr, dr)}
                expected = set(sorted(priority, key=lambda p: (-priority[p], p))[:40])
                self.assertEqual({r["path"] for r in rows if r["review"]}, expected)

    def test600_unique_decisions_and_reference_reproduction(self):
        reference = {r["path"]: r for r in read(CODE / "reference_paired.csv")}
        for arm, counts in (("A", (3, 14)), ("B", (3, 4))):
            canonical = {}
            for fold in range(3):
                first = load(RESULTS / f"runs/fold{fold}_{arm}_repeat1/predictions.json")
                canonical.update({r["path"]: r for r in first})
                for repeat in (2, 3):
                    later = load(RESULTS / f"runs/fold{fold}_{arm}_repeat{repeat}/predictions.json")
                    self.assertEqual([(r["path"], r["final_alarm"], r["review"]) for r in first], [(r["path"], r["final_alarm"], r["review"]) for r in later])
            self.assertEqual(len(canonical), 600)
            self.assertEqual(Counter(int(reference[p]["label"]) for p in canonical), {0: 300, 1: 300})
            fp = fn = 0
            for path, row in canonical.items():
                target = reference[path]
                expected = target["base"] == "1" if arm == "A" else target["score75_dark25_alarm"] == "True"
                self.assertEqual(bool(row["final_alarm"]), expected)
                fp += bool(row["final_alarm"]) and target["label"] == "0"
                fn += not row["final_alarm"] and target["label"] == "1"
            self.assertEqual((fp, fn), counts)


if __name__ == "__main__":
    unittest.main()
