"""Lightweight checks for published exploratory snapshots; no DL stack required."""
import csv
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'experiments/motor_unsup_20261205'
REPORT=ROOT/'reports/exploratory/motor_supervised_20261205'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

class MotorHandoffTests(unittest.TestCase):
    def test_specimen_disjoint_manifest(self):
        rows=read(CODE/'manifest_1000.csv')
        self.assertEqual(len(rows),1000)
        sets={role:{r['object_name'] for r in rows if r['role']==role} for role in ['train','validation','test']}
        self.assertEqual([len(sets[r]) for r in ['train','validation','test']],[60,20,20])
        self.assertFalse(sets['train']&sets['validation'] or sets['train']&sets['test'] or sets['validation']&sets['test'])
        for obj in set(r['object_name'] for r in rows):
            group=[r for r in rows if r['object_name']==obj]
            self.assertEqual(len(group),10)
            self.assertEqual(len({r['role'] for r in group}),1)
    def test_baseline_metrics_from_predictions(self):
        rows=[r for r in read(REPORT/'study/test_predictions.csv') if r['candidate']=='global']
        self.assertEqual(len(rows),200)
        normal=[r for r in rows if r['image_anomaly']=='0'];bad=[r for r in rows if r['image_anomaly']=='1']
        self.assertEqual(sum(r['predicted']=='1' for r in normal),5)
        self.assertEqual(sum(r['predicted']=='0' for r in bad),5)
        auc=sum((float(a['score'])>float(b['score']))+.5*(float(a['score'])==float(b['score'])) for a in bad for b in normal)/(len(normal)*len(bad))
        self.assertAlmostEqual(auc,.991)
    def test_patchcore_training_normal_only_and_same_test(self):
        audit=json.loads((REPORT/'patchcore_comparison/audit.json').read_text(encoding='utf-8'))
        manifest=read(CODE/'manifest_1000.csv')
        self.assertTrue(audit['passed']);self.assertEqual(len(audit['train_rows']),300)
        self.assertTrue(all(manifest[i]['role']=='train' and manifest[i]['image_anomaly']=='0' for i in audit['train_rows']))
        expected={r['img_path'] for r in manifest if r['role']=='test'}
        self.assertEqual(set(audit['test_paths']),expected)
    def test_focused_audit_keeps_blind_test_limit(self):
        audit=json.loads((REPORT/'baseline_audit/baseline_focused_audit.json').read_text(encoding='utf-8'))
        self.assertTrue(audit['focused_checks_passed'])
        self.assertEqual(audit['diagnostic_training']['maximum_parameter_change_between_probes'],0)
        self.assertFalse(audit['historical_exposure']['external_never_seen_blind_test'])

if __name__=='__main__':unittest.main()
