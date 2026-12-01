"""Validate the internal public-annotation manifest; no image decoding required."""
import argparse
import csv
from pathlib import Path, PurePosixPath

FIELDS = {'sample_id', 'category', 'split', 'image_path', 'mask_path', 'label', 'illumination', 'group_id'}

def validate(path, root=None, check_files=False):
    errors, warnings = [], []
    ids, images, groups = set(), set(), {}
    root = Path(root or '.').resolve()
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        missing = FIELDS - set(headers)
        if missing or len(headers) != len(set(headers)):
            return [f'Invalid headers; missing={sorted(missing)}; duplicates not allowed'], []
        count = 0
        for line, row in enumerate(reader, 2):
            count += 1
            if None in row or any(value is None for value in row.values()):
                errors.append(f'Line {line}: malformed CSV row')
                continue
            row = {key: value.strip() for key, value in row.items()}
            prefix = f'Line {line}: '
            for key in ('sample_id', 'category', 'split', 'image_path', 'label', 'illumination'):
                if not row[key]:
                    errors.append(prefix + f'{key} is required')
            if row['sample_id'] in ids:
                errors.append(prefix + 'duplicate sample_id')
            ids.add(row['sample_id'])
            image_key = str(PurePosixPath(row['image_path']))
            if image_key in images:
                errors.append(prefix + 'duplicate image_path')
            images.add(image_key)
            if row['split'] not in {'train', 'calibration', 'dev', 'test'}:
                errors.append(prefix + 'invalid split')
            if row['label'] not in {'0', '1'}:
                errors.append(prefix + 'label must be 0 or 1')
            if row['split'] in {'train', 'calibration'} and row['label'] != '0':
                errors.append(prefix + 'train/calibration must be normal-only')
            if row['label'] == '1' and not row['mask_path']:
                errors.append(prefix + 'anomalous sample requires mask_path')
            for key in ('image_path', 'mask_path'):
                value = row[key]
                if not value:
                    continue
                relative = PurePosixPath(value)
                if relative.is_absolute() or '..' in relative.parts or '\\' in value or ':' in value:
                    errors.append(prefix + f'{key} must be a safe relative POSIX path')
                    continue
                if check_files:
                    target = (root / value).resolve()
                    if not target.is_relative_to(root):
                        errors.append(prefix + f'{key} escapes dataset root')
                    elif not target.is_file():
                        errors.append(prefix + f'{key} file not found: {value}')
            if row['group_id']:
                key = (row['category'], row['group_id'])
                previous = groups.setdefault(key, row['split'])
                if previous != row['split']:
                    errors.append(prefix + 'group crosses splits')
            else:
                warnings.append(prefix + 'unknown group_id; group leakage not checked')
        if not count:
            errors.append('Manifest contains no samples')
    return errors, warnings

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--check-files', action='store_true')
    args = parser.parse_args()
    try:
        errors, warnings = validate(args.manifest, args.root, args.check_files)
    except (OSError, UnicodeError, csv.Error) as exc:
        parser.exit(2, f'Cannot read manifest: {exc}\n')
    for message in warnings:
        print('WARNING:', message)
    for message in errors:
        print('ERROR:', message)
    print(f'{len(errors)} error(s), {len(warnings)} warning(s). Image contents were not checked.')
    return 1 if errors else 0

if __name__ == '__main__':
    raise SystemExit(main())
