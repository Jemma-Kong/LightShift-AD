"""Check supplied checkpoint split metadata and package manifest hashes."""
from pathlib import Path
import csv, hashlib, json
import torch
S=Path(__file__).resolve().parent/'ring_fold0_20261206';root=Path(json.loads((S/'audit/preflight.json').read_text(encoding='utf-8'))['root'])
hashes=json.loads((root/'checksums.json').read_text())
cached={f"data/{r['img_path']}":r['sha256'] for r in json.loads((S/'audit/data_hashes.json').read_text())}
bad=[]
for k,v in hashes.items():
    path=(root/k).resolve();assert path.is_relative_to(root.resolve())
    actual=cached[k] if k in cached else hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
    if actual!=v:bad.append(k)
assert not bad,bad
rows=list(csv.DictReader((root/'Ring_fold0.csv').open(encoding='utf-8-sig')))
ckpt=torch.load(root/'fold0_initial/training/head.pt',map_location='cpu',weights_only=True)
assert ckpt['train_rows']==[i for i,r in enumerate(rows) if r['split']=='fit']
assert ckpt['validation_rows']==[i for i,r in enumerate(rows) if r['split']=='val']
assert ckpt['train_images']==320 and ckpt['validation_images']==80
result={k:v for k,v in ckpt.items() if k!='state_dict'}
result.update(package_manifest_entries_verified=len(hashes),package_hash_mismatches=bad,checkpoint_split_metadata_matches=True,qualification='Supplied CPU checkpoint metadata and source inspected; its historic execution was not independently rerun or live-guarded by this GPU run.')
(S/'audit/supplied_initial_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('PACKAGE_HASHES_AND_INITIAL_SPLITS_VERIFIED',len(hashes),flush=True)
