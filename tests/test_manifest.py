import csv
import tempfile
import unittest
from pathlib import Path
from scripts.validate_manifest import validate, FIELDS

class ManifestTests(unittest.TestCase):
    def check_rows(self, rows, check_files=False):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.csv'
            with path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=sorted(FIELDS))
                writer.writeheader()
                writer.writerows(rows)
            return validate(path, folder, check_files)

    def sample(self, **changes):
        row = dict(sample_id='a', category='demo', split='train', image_path='a.png', mask_path='', label='0', illumination='unknown', group_id='scene')
        row.update(changes)
        return row

    def test_valid_normal(self):
        self.assertEqual(self.check_rows([self.sample()]), ([], []))

    def test_anomaly_training_rejected(self):
        errors, _ = self.check_rows([self.sample(label='1', mask_path='mask.png')])
        self.assertTrue(any('normal-only' in e for e in errors))

    def test_scene_leakage(self):
        rows = [self.sample(), self.sample(sample_id='b', image_path='b.png', split='test')]
        self.assertTrue(any('crosses splits' in e for e in self.check_rows(rows)[0]))

    def test_duplicate_image_alias(self):
        rows = [self.sample(), self.sample(sample_id='b', image_path='./a.png')]
        self.assertTrue(any('duplicate image' in e for e in self.check_rows(rows)[0]))

    def test_unsafe_paths(self):
        for path in ('../a.png', '/a.png', 'C:/a.png', 'folder\\a.png'):
            with self.subTest(path=path):
                self.assertTrue(self.check_rows([self.sample(image_path=path)])[0])

    def test_missing_mask(self):
        self.assertTrue(self.check_rows([self.sample(split='dev', label='1')])[0])

    def test_missing_file(self):
        self.assertTrue(self.check_rows([self.sample()], check_files=True)[0])

    def test_unknown_group_warns(self):
        errors, warnings = self.check_rows([self.sample(group_id='')])
        self.assertFalse(errors)
        self.assertTrue(warnings)

    def test_empty_manifest(self):
        self.assertTrue(self.check_rows([])[0])

if __name__ == '__main__':
    unittest.main()
