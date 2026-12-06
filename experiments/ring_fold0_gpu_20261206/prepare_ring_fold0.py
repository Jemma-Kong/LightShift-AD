"""Materialize Ring view 000 development images and masks from the official archive."""
import csv
import hashlib
import io
import os
import struct
import time
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
URL = "https://huggingface.co/datasets/ChengYuQi99/M2AD/resolve/main/Ring.zip"
SIZE = 16564602406

def read_range(start, length):
    end = start + length - 1
    for attempt in range(5):
        try:
            r = requests.get(URL, params={"ring_view0": f"{start}-{end}"}, headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 90))
            r.raise_for_status()
            if r.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}" or len(r.content) != length:
                raise IOError("Unexpected partial response")
            return r.content
        except (requests.RequestException, IOError):
            if attempt == 4:
                raise
            time.sleep(1 + attempt)

class Archive(io.BytesIO):
    def __init__(self):
        self.pos = 0
    def tell(self):
        return self.pos
    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + offset
        return self.pos
    def read(self, n=-1):
        n = SIZE-self.pos if n<0 else min(n,SIZE-self.pos)
        if n <= 0:
            return b""
        data = read_range(self.pos,n)
        self.pos += n
        return data

def fetch(info):
    dest = ROOT/"data"/info.filename
    if dest.exists() and zlib.crc32(dest.read_bytes()) == info.CRC:
        return
    blob = read_range(info.header_offset,info.compress_size+512)
    name, extra = struct.unpack_from("<HH",blob,26)
    offset = 30+name+extra
    raw = blob[offset:offset+info.compress_size]
    if len(raw) != info.compress_size:
        raw = read_range(info.header_offset+offset, info.compress_size)
    if info.compress_type == 8:
        raw = zlib.decompress(raw,-15)
    if len(raw)!=info.file_size or zlib.crc32(raw)!=info.CRC:
        raise IOError(info.filename)
    Image.open(io.BytesIO(raw)).verify()
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_suffix(".partial")
    tmp.write_bytes(raw)
    os.replace(tmp,dest)

if __name__=="__main__":
    with (ROOT/"Ring_development_folds.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    groups=defaultdict(set)
    for row in rows:
        if row["heldout_fold"]!="0":
            groups[row["object_anomaly"]].add(row["object_name"])
    val=set()
    for names in groups.values():
        val.update(sorted(names,key=lambda name:hashlib.sha256(("ring-val0/"+name).encode()).digest())[:4])
    for row in rows:
        row["split"]="held" if row["heldout_fold"]=="0" else "val" if row["object_name"] in val else "fit"
    assert [sum(r["split"]==s for r in rows) for s in ("fit","val","held")]==[320,80,200]
    with (ROOT/"Ring_fold0.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    paths=sorted({r[k] for r in rows for k in ("img_path","mask_path") if r[k]})
    with zipfile.ZipFile(Archive()) as archive:
        infos=[archive.getinfo(p) for p in paths]
    print("Fetching",len(infos),"unique files",flush=True)
    with ThreadPoolExecutor(12) as pool:
        for i,_ in enumerate(pool.map(fetch,infos),1):
            if i%50==0 or i==len(infos):print(i,flush=True)
