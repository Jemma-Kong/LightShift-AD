"""100 real Motor specimens x 10 real illuminations, one fixed view; specimen split."""
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import zlib

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
from motor_20261205.download_motor import fetch,URL,REV,SIZE

def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),quoting=csv.QUOTE_ALL);w.writeheader();w.writerows(rows)

def main():
    import numpy as np
    rows=json.loads((BASE/'official_motor_view000_metadata.json').read_text(encoding='utf-8'))
    assert len(rows)==1000 and len({r['img_path'] for r in rows})==1000
    rng=np.random.default_rng(42);roles={}
    for label in (0,1):
        objects=sorted({r['object_name'] for r in rows if r['object_anomaly']==label})
        assert len(objects)==50
        order=rng.permutation(objects)
        for i,obj in enumerate(order):roles[obj]='train' if i<30 else 'validation' if i<40 else 'test'
    rows=sorted([{**r,'role':roles[r['object_name']]} for r in rows],key=lambda r:(r['role'],r['img_path']))
    write_csv(BASE/'manifest_1000.csv',rows)
    for role,n in [('train',600),('validation',200),('test',200)]:
        group=[r for r in rows if r['role']==role]
        assert len(group)==n and sum(r['image_anomaly'] for r in group)==n//2
        for obj in {r['object_name'] for r in group}:assert len([r for r in group if r['object_name']==obj])==10
    inventory={r['path']:r for r in json.loads((BASE/'official_zip_inventory.json').read_text(encoding='utf-8'))}
    selected=[inventory[r['img_path']] for r in rows]
    print('SELECTED',len(selected),'BYTES',sum(r['bytes'] for r in selected),flush=True)
    def one(item):
        path=BASE/'data'/item['path'];crc=int(item['crc32'],16)
        raw=None
        for existing in [path,BASE.parent/'motor_20261205/data'/item['path']]:
            if existing.is_file() and existing.stat().st_size==item['bytes']:
                b=existing.read_bytes()
                if zlib.crc32(b)==crc:raw=b;break
        if raw is None:
            start=item['header_offset'];end=min(SIZE-1,start+30+len(item['path'].encode())+item['compress_size']+4095)
            data=fetch(start,end);assert data[:4]==b'PK\x03\x04'
            nl,el=struct.unpack_from('<HH',data,26);offset=30+nl+el
            packed=data[offset:offset+item['compress_size']]
            raw=zlib.decompress(packed,-15) if item['compress_type']==8 else packed
            assert len(raw)==item['bytes'] and zlib.crc32(raw)==crc
        if not path.exists():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
        return {'path':item['path'],'bytes':len(raw),'crc32':item['crc32'],'sha256':hashlib.sha256(raw).hexdigest()}
    downloaded=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for f in concurrent.futures.as_completed([pool.submit(one,r) for r in selected]):
            downloaded.append(f.result())
            if len(downloaded)%50==0:print('VERIFIED',len(downloaded),'/1000',flush=True)
    save(BASE/'data_provenance.json',{'source_url':URL,'revision':REV,'archive_bytes':SIZE,
        'official_metadata_source':'jsons.zip/meta_unsupervised.json','view':'000','illuminations':'01..10',
        'new_split':'60/20/20 specimens, stratified 30/10/10 per object-anomaly class, numpy default_rng42',
        'label':'official image_anomaly; 14 defect images flagged detectable=False remain included',
        'historical_note':'New split within this experiment; some specimens/images appeared in earlier project experiments. No claim of external never-seen data.',
        'files':sorted(downloaded,key=lambda r:r['path'])})
    print('DATA_READY',flush=True)

if __name__=='__main__':main()
