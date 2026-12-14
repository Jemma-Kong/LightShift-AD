"""Download only manifest members of the immutable official Motor ZIP."""
import concurrent.futures
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import struct
import time
import urllib.request
import zipfile
import zlib

BASE=Path(__file__).resolve().parent
REV='05abc5d03167354a7ef98541236b5c0bd00abadf'
URL=f'https://huggingface.co/datasets/ChengYuQi99/M2AD/resolve/{REV}/Motor.zip?download=true'
SIZE=14955220087

def fetch(start,end):
    for attempt in range(5):
        try:
            req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req,timeout=90) as r:
                if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}':
                    raise RuntimeError(f'Unexpected HTTP range: {r.status}, {r.headers.get("Content-Range")}')
                data=r.read()
                if len(data)!=end-start+1:raise RuntimeError('Incomplete range')
                return data
        except Exception as e:
            print(f'Range {start}-{end} retry {attempt+1}: {type(e).__name__}: {e}',flush=True)
            if attempt==4:raise
            time.sleep(min(2**attempt,8))

class RemoteZip(io.RawIOBase):
    def __init__(self):self.pos=0
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else SIZE+offset
        return self.pos
    def read(self,size=-1):
        end=SIZE if size<0 else min(self.pos+size,SIZE)
        if end<=self.pos:return b''
        data=fetch(self.pos,end-1);self.pos=end;return data

def main():
    with (BASE/'input/Motor_two_lights_manifest.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==200 and len({r['img_path'] for r in rows})==200
    wanted={r['img_path'] for r in rows}
    # Masks are optional context for case galleries; never used in training or calibration.
    wanted|={r['mask_path'] for r in rows if r['mask_path']}
    with zipfile.ZipFile(RemoteZip()) as z:infos=z.infolist()
    matches={i.filename:i for i in infos if i.filename in wanted}
    missing=wanted-matches.keys()
    if missing:
        print('First ZIP paths:',[i.filename for i in infos[:20]],flush=True)
        raise RuntimeError(f'Missing manifest files: {sorted(missing)}')
    selected=[matches[name] for name in sorted(wanted)]
    print(f'Official ZIP entries: {len(infos)}; selected {len(selected)} (200 photos plus optional unique masks); uncompressed bytes {sum(i.file_size for i in selected):,}',flush=True)
    (BASE/'zip_selected_inventory.json').write_text(json.dumps([{'path':i.filename,'bytes':i.file_size,'crc32':f'{i.CRC:08x}'} for i in selected],indent=2),encoding='utf-8')
    def one(i):
        rel=PurePosixPath(i.filename)
        assert not rel.is_absolute() and '..' not in rel.parts
        target=BASE/'data'/Path(*rel.parts)
        raw=None
        if target.is_file() and target.stat().st_size==i.file_size:
            b=target.read_bytes()
            if zlib.crc32(b)==i.CRC:raw=b
        if raw is None:
            # 4KiB allowance includes the variable-length local extra field.
            end=min(SIZE-1,i.header_offset+30+len(i.filename.encode())+i.compress_size+4095)
            data=fetch(i.header_offset,end)
            assert data[:4]==b'PK\x03\x04'
            namelen,extralen=struct.unpack_from('<HH',data,26)
            start=30+namelen+extralen;packed=data[start:start+i.compress_size]
            assert len(packed)==i.compress_size
            assert i.compress_type in (0,8)
            raw=zlib.decompress(packed,-15) if i.compress_type==8 else packed
            assert len(raw)==i.file_size and zlib.crc32(raw)==i.CRC,i.filename
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        return {'path':i.filename,'bytes':len(raw),'crc32':f'{i.CRC:08x}','sha256':hashlib.sha256(raw).hexdigest()}
    result=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(one,i) for i in selected]
        for f in concurrent.futures.as_completed(futures):
            result.append(f.result())
            if len(result)%20==0 or len(result)==len(selected):print(f'CRC verified {len(result)}/{len(selected)}',flush=True)
    (BASE/'data_provenance.json').write_text(json.dumps({'source_url':URL,'revision':REV,'archive_bytes':SIZE,
        'archive_lfs_sha256':'eeffdb29450b5ffc5cb9bbc85afa5010ee633eefb87c4515c0f20b74f93e3e0f',
        'archive_hash_note':'Published upstream hash; full 15GB ZIP was not downloaded or independently hashed.',
        'photo_count':200,'files':sorted(result,key=lambda r:r['path'])},indent=2),encoding='utf-8')
    print('DOWNLOAD_COMPLETE',flush=True)

if __name__=='__main__':main()
