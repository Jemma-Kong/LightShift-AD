"""Download and verify the frozen Ring input; never persist credentials."""
import hashlib
import json
from pathlib import Path
import zipfile
from github_publication import session, api, PREFIX

root = Path(__file__).resolve().parent / 'ring_fold0_20261206'
root.mkdir(exist_ok=True)
expected = '2ad1680cd20d2097b05ec1500e6078d2c3cc08807e2414ac960761483fe0ac52'
size = 907786139
dest = root / 'ring_fold0_gpu_handoff.zip'
s = session()
asset = api(s, 'GET', PREFIX + '/releases/471001919/assets?per_page=100')[0]
assert asset['name'] == dest.name and asset['size'] == size
if not dest.exists():
    partial = dest.with_suffix('.zip.partial')
    if partial.exists():
        preserved=root/'stalled_stream_preserved.partial'
        assert not preserved.exists()
        partial.rename(preserved)
    h = hashlib.sha256()
    # Browser asset URL avoids a proxy returning cached JSON/404 for the API.
    import time
    # The release asset is still 'starter'. The handoff branch independently
    # commits the exact same LFS SHA256 and byte count; retrieve that object.
    url='https://media.githubusercontent.com/media/Jemma-Kong/LightShift-AD/341b7c82ef63432b9a37b4bc6c9f5214cc66d0ea/handoff/ring_fold0_gpu_handoff.zip'
    from concurrent.futures import ThreadPoolExecutor
    import requests
    chunks=root/'download_chunks';chunks.mkdir(exist_ok=True)
    block=8*1024*1024
    def fetch(start):
        end=min(size-1,start+block-1);p=chunks/f'{start:012d}.bin'
        if p.exists():
            assert p.stat().st_size == end-start+1
            return p
        for attempt in range(4):
            try:
                r=requests.get(url,params={'part':start},headers={'Range':f'bytes={start}-{end}'},timeout=(20,60))
                assert r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{size}'
                assert len(r.content)==end-start+1
                p.write_bytes(r.content);return p
            except Exception:
                if attempt==3:raise
                time.sleep(1)
    count=last=0
    with partial.open('xb') as f, ThreadPoolExecutor(max_workers=6) as pool:
        for p in pool.map(fetch,range(0,size,block)):
            data=p.read_bytes();f.write(data);h.update(data);count+=len(data)
            if count-last>=64*1024*1024:
                print('DOWNLOAD',count,'/',size,flush=True);last=count
    assert count == size and h.hexdigest() == expected, (count,h.hexdigest())
    partial.replace(dest)
assert dest.stat().st_size == size
h=hashlib.sha256()
with dest.open('rb') as f:
    for chunk in iter(lambda:f.read(4*1024*1024), b''):h.update(chunk)
assert h.hexdigest() == expected
print('SHA256_VERIFIED',expected,flush=True)
extract=root/'input'
assert not extract.exists(), 'Do not overwrite an existing extraction'
with zipfile.ZipFile(dest) as z:
    for item in z.infolist():
        target=(extract/item.filename).resolve()
        assert target.is_relative_to(extract.resolve()), item.filename
        assert not (item.external_attr >> 16) & 0o170000 == 0o120000
    assert z.testzip() is None
    print('ZIP_CRC_VERIFIED',len(z.infolist()),flush=True)
    z.extractall(extract)
(root/'input_provenance.json').write_text(json.dumps({'release':'https://github.com/Jemma-Kong/LightShift-AD/releases/tag/ring-fold0-gpu-20261206','asset_id':asset['id'],'download_source':'Git LFS media at handoff/ring-fold0-complete, commit 341b7c82ef63432b9a37b4bc6c9f5214cc66d0ea; release endpoint 404, asset state starter','bytes':size,'sha256':expected,'zip_crc':'all entries passed','git_source_commit':'1936e7487f9961461aef0b956cc640134f41d01c'},indent=2),encoding='utf-8')
print('EXTRACTED',extract,flush=True)
