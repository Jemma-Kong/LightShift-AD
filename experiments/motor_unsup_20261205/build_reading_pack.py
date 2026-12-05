"""Small forwarding package: full explanation, source, metric tables and audit trails."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

BASE=Path(__file__).resolve().parent
FULL=BASE.parent/'交接文件夹_20261205_无监督光照与专家模型'
DEST=BASE.parent/'给Jemma的Codex_无监督光照_代码结果阅读包'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    DEST.mkdir(exist_ok=False)
    for f in FULL.rglob('*'):
        if not f.is_file():continue
        rel=f.relative_to(FULL)
        if any(part in ['data','weights','部署模型'] for part in rel.parts):continue
        if f.suffix in ['.pt','.npy','.zip']:continue
        if rel.as_posix()=='sha256.json':
            shutil.copy2(f,DEST/'完整版文件索引_SHA256.json');continue
        p=DEST/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,p)
    for f in ['cpu_inference_smoke.csv','cpu_inference_smoke.log']:
        shutil.copy2(BASE/f,DEST/f)
    (DEST/'00_阅读包范围_先读.txt').write_text('''这是便于转发给Jemma那边Codex的“代码与结果阅读包”。
用户完整原文、执行策略、全部实际代码、候选结果表、训练日志、审计记录、误判案例均保留。
为了便于转发，省略了1000张训练原图、全部神经模型张量、路由数组和官方预训练权重。
因此它适合阅读、复核设计和续接任务，不是可立即训练或推理的自包含模型包。
完整约2.08GB交接ZIP和同名交接文件夹另行提供，其中包含原图和全部18个模型checkpoint及最终部署模型。
本包保留的“完整版文件索引_SHA256.json”描述完整包；本包自己的文件校验请使用sha256.json。

优先读：03_给Jemma那边Codex的交接说明.txt、04_数据泄露与机器预习审计.txt。
报告中提及“全部原图、全部checkpoint、部署模型”的目录范围是指完整交接包，本阅读包有意省略这些大文件。
训练复跑脚本需要完整包的data和weights目录；不要误以为本阅读包中丢失了训练所需数据。
补充：CPU图像推理入口已实际运行两张图，记录一并提供。正式冻结指标及数值一致性审计使用GPU；CPU分数有数值差异，不承诺逐位复现GPU概率。
这只是交接材料，不构成对外发送动作；由用户将本包转交给另一位Codex。
''',encoding='utf-8-sig')
    html=DEST/'结果总览.html';s=html.read_text(encoding='utf-8');s=s.replace('<h1>','<p><strong>当前为轻量阅读包：原图与checkpoint见另附完整交接包。</strong></p><h1>',1);html.write_text(s,encoding='utf-8')
    files=sorted(p for p in DEST.rglob('*') if p.is_file());hashes={p.relative_to(DEST).as_posix():sha(p) for p in files}
    (DEST/'sha256.json').write_text(json.dumps(hashes,indent=2,ensure_ascii=False),encoding='utf-8');files.append(DEST/'sha256.json')
    archive=DEST.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:z.write(f,arcname=f.relative_to(DEST.parent).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,value in hashes.items():assert hashlib.sha256(z.read(DEST.name+'/'+name)).hexdigest()==value
    archive.with_suffix('.zip.sha256.txt').write_text(sha(archive)+'  '+archive.name+'\n',encoding='utf-8')
    print('READING_PACK_VERIFIED',archive,archive.stat().st_size,'BYTES',len(files),'FILES')

if __name__=='__main__':main()
