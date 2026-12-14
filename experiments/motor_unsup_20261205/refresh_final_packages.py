"""Finalize the augmented handover, then split the large ZIP for GitHub Releases."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

BASE=Path(__file__).resolve().parent
H=BASE.parent/'交接文件夹_20261205_无监督光照与专家模型'
UPLOAD=BASE.parent/'github_release_assets'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def archive(folder,target):
    files=sorted(f for f in folder.rglob('*') if f.is_file() and f.name!='sha256.json')
    hashes={f.relative_to(folder).as_posix():sha(f) for f in files}
    (folder/'sha256.json').write_text(json.dumps(hashes,indent=2,ensure_ascii=False),encoding='utf-8');files.append(folder/'sha256.json')
    print('ARCHIVING',folder.name,len(files),'files',flush=True)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        for f in files:z.write(f,arcname=f.relative_to(folder.parent).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix.lower() in ['.png','.jpg','.npz','.zip'] else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(target) as z:
        for rel,value in hashes.items():
            digest=hashlib.sha256()
            with z.open(folder.name+'/'+rel) as f:
                for chunk in iter(lambda:f.read(4*1024*1024),b''):digest.update(chunk)
            assert digest.hexdigest()==value,rel
    value=sha(target);target.with_suffix('.zip.sha256.txt').write_text(value+'  '+target.name+'\n',encoding='utf-8')
    print('ARCHIVE_VERIFIED',target.name,target.stat().st_size,value,flush=True)
    return value

def main():
    UPLOAD.mkdir(exist_ok=True)
    license_folder=H/'第三方来源与许可';shutil.copytree(BASE/'third_party',license_folder,dirs_exist_ok=True)
    notes='''2026-12-05追加交接内容：统一监督基线专题与PatchCore同划分对照

统一监督基线专题/：完整模型思路、真实训练与推理代码、独立单文件模型、400条训练外预测、全部10张测试误判原图、专项隔离探针与来源审计。
专项检查未发现本轮训练/选型泄露；翻转全部test标签，原同一训练函数的一轮诊断参数完全一致，test特征读取0；原研究模型和正式结果哈希不变。
用了ImageNet迁移学习，不是从零训练；没有逐张排查其全部预训练原图，也不是严格外部盲测。

PatchCore同划分对照/：只用train300正常图建库，validation200、test200与监督模型完全相同。
监督统一模型：AUROC0.9910，FP5/100，FN5/100，召回95%。
光照2组监督专家：AUROC0.9909，FP6/100，FN7/100，召回93%。
PatchCore验证BAC工作点：AUROC0.6824，FP46/100，FN36/100，召回64%。
PatchCore正常校准95%分位：FP10/100，FN65/100，召回35%；均值+3σ：FP1/100，FN83/100，召回17%。
所有工作点在PatchCore测试分数计算前冻结。主工作点额外使用验证缺陷标签，另两条仅使用正常验证图；全部完整保留，没有按测试效果挑阈值。
这对照满足同划分和同测试路径，但监督模型额外有训练缺陷标签，骨干与输入尺寸也不同，不是等信息、等预算下的纯算法胜负。
这是看到前轮监督结果后的探索性追加对照，不宣称预先盲测。

仓库与发布入口：https://github.com/Jemma-Kong/LightShift-AD
研究交接Release：https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-handoff-20261205
按仓库CONTRIBUTING流程通过任务分支和PR交接，保留他人审查，不直接合并main。
第三方权重、数据来源与许可均单独保留，不授予它们本项目未确定的许可证。
'''
    (H/'05_新增基线与PatchCore对照_先读.txt').write_text(notes,encoding='utf-8-sig')
    for name in ['00_先读_结果与使用说明.txt','03_给Jemma那边Codex的交接说明.txt','04_数据泄露与机器预习审计.txt']:
        p=H/name;old=p.read_text(encoding='utf-8-sig');p.write_text(old+'\n\n'+notes,encoding='utf-8-sig')
    page=H/'结果总览.html';s=page.read_text(encoding='utf-8');s=s.replace('</html>','<h2>新增统一监督基线专题与PatchCore同划分对照</h2><p><a href="统一监督基线专题/00_基线模型完整说明.txt">基线完整模型、思路与专项审计</a>；<a href="PatchCore同划分对照/00_对照结论与监督差异.txt">PatchCore同划分对照</a>。</p><p>PatchCore AUROC0.6824，监督统一模型0.9910。标签监督、骨干和输入尺寸的差异已披露，全部工作点保留。此次追加是探索性对照，不能转称外部盲测。</p></html>');page.write_text(s,encoding='utf-8')
    research=H/'研究复现/motor_unsup_20261205'
    for f in ['prepare_weights.py','baseline_focus_audit.py','predict_baseline.py','train_baseline.py','refresh_final_packages.py']:
        shutil.copy2(BASE/f,research/f)
    # Small, independently runnable baseline package with the exact full checkpoint.
    topic=H/'统一监督基线专题';shutil.copytree(license_folder,topic/'第三方来源与许可')
    archive(topic,UPLOAD/'motor_supervised_baseline_20261205.zip')
    full=H.with_suffix('.zip');full_hash=archive(H,full)
    # Release asset cap is2GiB. Split into512MiB chunks, preserving the exact full ZIP.
    parts=[];part_size=512*1024*1024
    with full.open('rb') as source:
        index=1
        while True:
            first=source.read(4*1024*1024)
            if not first:break
            target=UPLOAD/f'motor_handoff_20261205_full.zip.part{index:02d}'
            with target.open('wb') as f:
                f.write(first);remaining=part_size-len(first)
                while remaining:
                    chunk=source.read(min(4*1024*1024,remaining))
                    if not chunk:break
                    f.write(chunk);remaining-=len(chunk)
            parts.append({'name':target.name,'bytes':target.stat().st_size,'sha256':sha(target)});index+=1
    joined=hashlib.sha256()
    for part in parts:
        with (UPLOAD/part['name']).open('rb') as f:
            for chunk in iter(lambda:f.read(4*1024*1024),b''):joined.update(chunk)
    assert joined.hexdigest()==full_hash
    manifest={'full_archive_name':'motor_handoff_20261205_full.zip','full_archive_bytes':full.stat().st_size,'full_archive_sha256':full_hash,'parts':parts}
    (UPLOAD/'full_archive_parts.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    joiner='''from pathlib import Path
import hashlib,json
b=Path(__file__).resolve().parent
m=json.loads((b/'full_archive_parts.json').read_text(encoding='utf-8'))
out=b/m['full_archive_name']
assert not out.exists(), 'Output already exists; preserve it or choose another directory'
whole=hashlib.sha256()
with out.open('wb') as target:
 for part in m['parts']:
  h=hashlib.sha256()
  with (b/part['name']).open('rb') as source:
   for chunk in iter(lambda:source.read(4*1024*1024),b''):
    h.update(chunk);whole.update(chunk);target.write(chunk)
  assert h.hexdigest()==part['sha256'],part['name']
assert whole.hexdigest()==m['full_archive_sha256']
print('VERIFIED_JOINED_ZIP',out)
'''
    (UPLOAD/'join_handoff_parts.py').write_text(joiner,encoding='utf-8')
    print('FULL_ZIP_AND_RELEASE_PARTS_VERIFIED',manifest,flush=True)

if __name__=='__main__':main()
