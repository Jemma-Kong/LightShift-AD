"""Fetch the two exact official ImageNet weight files needed to reproduce the study."""
import hashlib
from pathlib import Path
import urllib.request

BASE=Path(__file__).resolve().parent
FILES=[
    (BASE/'weights/resnet18-f37072fd.pth','https://download.pytorch.org/models/resnet18-f37072fd.pth','f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'),
    (BASE.parent/'交接文件夹_20261204_vial/weights/hub/checkpoints/wide_resnet50_2-95faca4d.pth','https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth','95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8'),
]
if __name__=='__main__':
    for target,url,expected in FILES:
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():urllib.request.urlretrieve(url,target)
        actual=hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual==expected,f'Weight checksum mismatch: {target}'
        print('VERIFIED_OFFICIAL_INITIAL_WEIGHT',target,actual)
