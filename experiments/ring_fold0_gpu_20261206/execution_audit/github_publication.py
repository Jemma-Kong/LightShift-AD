"""Publish the explicitly authorized handover using cached GitHub credentials.

Credentials remain in memory and are never printed or written to files.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlencode

import requests

ROOT=Path(__file__).resolve().parent
REPO=ROOT/'github_handoff/LightShift-AD'
ASSETS=ROOT/'github_release_assets'
STATE=ROOT/'github_publication_state.json'
OWNER='Jemma-Kong';NAME='LightShift-AD';PREFIX=f'/repos/{OWNER}/{NAME}'
TAG='motor-handoff-20261205';BRANCH='codex/motor-handoff-20261205'

def save(d):STATE.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def session():
    env=os.environ.copy();env['GIT_TERMINAL_PROMPT']='0';env['GCM_INTERACTIVE']='Never'
    p=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',capture_output=True,text=True,env=env,check=True)
    fields=dict(x.split('=',1) for x in p.stdout.splitlines() if '=' in x)
    s=requests.Session();s.headers.update({'Authorization':'Bearer '+fields['password'],'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28'})
    return s
def api(s,method,path,data=None,allowed=()):
    r=s.request(method,'https://api.github.com'+path,json=data,timeout=(30,90))
    if r.status_code in allowed:return None
    if not r.ok:raise RuntimeError(f'GitHub {method} {path}: HTTP{r.status_code} {r.text[:800]}')
    return r.json() if r.content else None

def create(s):
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    body=f'''## 问题与变化
交接Motor的统一监督ResNet18基线、无监督光照路由及同划分PatchCore对照，保留完整思想、实际代码、冻结结果及泄露审计。原normal-only主线与其协议不变。

同200张内部保留图：统一监督AUROC0.9910、FP5/FN5；两组专家0.9909、FP6/FN7；PatchCore验证BAC工作点0.6824、FP46/FN36。另公开正常校准95%及3σ两条工作点。

## 验证
- `python -m unittest discover -s tests -v`：13项通过。
- `python scripts/validate_manifest.py examples/manifest.csv`：0错误0警告。
- 17个实验Python文件语法检查通过；真实RTX5070 Laptop GPU运行、逐图指标复算、原图推理核验已完成。
- 统一基线专项隔离探针：翻转全部测试标签，诊断训练参数完全相同，test特征读取0；原模型及测试结果SHA未变。
- 当前提交`{commit}`是实际执行后固定源码/结果的回溯快照；本地提交后工作区干净。执行环境、种子、manifest、完整命令与原始日志见Release和交接说明。

## 影响与限制
新监督训练使用缺陷标签，且骨干/尺寸有差异，不能作等监督信息、等预算下的纯算法胜负。所有测试实物历史均被项目观察过，不是外部盲测。PatchCore是看到监督结果后追加的探索性同划分对照。

大型数据、模型和日志不进入Git；[研究交接Release](https://github.com/{OWNER}/{NAME}/releases/tag/{TAG})提供阅读包、可运行基线模型及完整包分卷。请按CONTRIBUTING由另一成员审查后再合并。
'''
    (ROOT/'github_pr_body.md').write_text(body,encoding='utf-8')
    pulls=api(s,'GET',PREFIX+'/pulls?'+urlencode({'state':'open','head':OWNER+':'+BRANCH}))
    pr=pulls[0] if pulls else api(s,'POST',PREFIX+'/pulls',{'title':'Motor监督基线与无监督光照交接：同划分PatchCore对照及泄露审计','head':BRANCH,'base':'main','body':body})
    release_body=f'''探索性研究交接，对应PR#{pr['number']}，源码快照`{commit}`；未直接合并main。

## 选择下载包
- `motor_handoff_20261205_reading.zip`：完整思想、代码、结果表、训练与审计记录、案例；省略大型权重与全部原图。
- `motor_supervised_baseline_20261205.zip`：统一监督基线完整单文件模型、训练/推理入口、思路、逐图结果及专项审计，可独立CPU/CUDA推理。
- 完整交接约2.36GB，分为5个`motor_handoff_20261205_full.zip.partNN`。下载全部分卷和`full_archive_parts.json`、`join_handoff_parts.py`，同目录运行`python join_handoff_parts.py`，自动逐卷及整体SHA256校验后生成完整ZIP。
- `SHA256SUMS.txt`记录所有上传资产的哈希。

## 结果与边界
同200张内部保留图：统一监督模型AUROC0.9910，FP5/100正常、FN5/100缺陷、召回95%；两组专家0.9909、FP6/FN7、召回93%；PatchCore主工作点0.6824、FP46/FN36、召回64%。另外公开正常95%校准和3σ两种工作点，不按测试挑最优。
监督模型额外使用训练缺陷标签，骨干和输入尺寸也不同；主PatchCore工作点还用了验证缺陷标签定阈值，正常-only参考单独列出。

本轮训练与选型隔离检查通过，但测试20个实物历史均出现过，200张中40张为旧I01/I02，不能称为外部盲测。初始化用了官方ImageNet迁移学习，没有逐张排查其原始训练图，因此不能宣称任何来源绝对未预习。
专项同函数探针翻转测试标签后，诊断参数逐项相同且test特征读取0；正式权重、阈值和测试结果未变。来源、许可与原始失败审计记录随包保留。
'''
    release=api(s,'GET',PREFIX+'/releases/tags/'+TAG,allowed=(404,))
    if release is None:release=api(s,'POST',PREFIX+'/releases',{'tag_name':TAG,'target_commitish':commit,'name':'Motor研究交接：监督基线、光照专家与PatchCore同划分对照（2026-12-05）','body':release_body,'draft':True,'prerelease':True})
    state={'repository':f'{OWNER}/{NAME}','branch':BRANCH,'commit':commit,'pr_number':pr['number'],'pr_url':pr['html_url'],'release_id':release['id'],'release_url':release['html_url'],'tag':TAG,'uploaded_assets':[]}
    if STATE.exists():state['uploaded_assets']=json.loads(STATE.read_text(encoding='utf-8')).get('uploaded_assets',[])
    save(state);print('PR_CREATED',pr['html_url'],'DRAFT_RELEASE_CREATED',release['id'],flush=True)

class ProgressFile:
    def __init__(self,path):self.path=path;self.file=path.open('rb');self.size=path.stat().st_size;self.sent=0;self.last=0
    def __len__(self):return self.size
    def tell(self):return self.file.tell()
    def seek(self,*args):return self.file.seek(*args)
    def read(self,n=-1):
        data=self.file.read(n);self.sent+=len(data)
        if self.sent-self.last>=32*1024*1024 or self.sent==self.size:
            print('UPLOAD_PROGRESS',self.path.name,self.sent,'/',self.size,flush=True);self.last=self.sent
        return data
    def close(self):self.file.close()

def upload(s):
    state=json.loads(STATE.read_text(encoding='utf-8'));rid=state['release_id']
    release=api(s,'GET',PREFIX+f'/releases/{rid}');base=release['upload_url'].split('{')[0]
    order=['motor_handoff_20261205_reading.zip','motor_supervised_baseline_20261205.zip','SHA256SUMS.txt','full_archive_parts.json','join_handoff_parts.py']
    order.extend(p.name for p in sorted(ASSETS.glob('motor_handoff_20261205_full.zip.part*')))
    for name in order:
        path=ASSETS/name;expected=sha(path);size=path.stat().st_size
        for attempt in range(1,4):
            remote=api(s,'GET',PREFIX+f'/releases/{rid}/assets?per_page=100');existing=next((r for r in remote if r['name']==name),None)
            if existing and existing['state']=='uploaded':
                assert existing['size']==size,name
                if existing.get('digest'):assert existing['digest']=='sha256:'+expected,name
                item=existing;print('ALREADY_UPLOADED_VERIFIED',name,flush=True);break
            if existing:
                assert existing['state']!='uploaded'
                api(s,'DELETE',PREFIX+f"/releases/assets/{existing['id']}")
            stream=ProgressFile(path)
            try:
                print('UPLOAD_START',name,'attempt',attempt,'bytes',size,flush=True)
                r=s.post(base+'?'+urlencode({'name':name}),data=stream,headers={'Content-Type':'application/octet-stream','Content-Length':str(size)},timeout=(45,900))
                if not r.ok:raise RuntimeError(f'Upload HTTP{r.status_code}: {r.text[:500]}')
                item=r.json();assert item['size']==size and item['state']=='uploaded'
                if item.get('digest'):assert item['digest']=='sha256:'+expected
                print('ASSET_UPLOADED_VERIFIED',name,item['id'],'server_digest',item.get('digest'),flush=True);break
            except Exception as exc:
                print('UPLOAD_RETRY',name,type(exc).__name__,str(exc)[:500],flush=True)
                if attempt==3:raise
                time.sleep(2*attempt)
            finally:stream.close()
        record={'name':name,'id':item['id'],'size':size,'sha256':expected,'server_digest':item.get('digest'),'url':item['browser_download_url']}
        state['uploaded_assets']=[a for a in state['uploaded_assets'] if a['name']!=name]+[record];save(state)
    print('ALL_RELEASE_ASSETS_UPLOADED',len(state['uploaded_assets']),flush=True)

def publish(s):
    state=json.loads(STATE.read_text(encoding='utf-8'));rid=state['release_id']
    remote=api(s,'GET',PREFIX+f'/releases/{rid}/assets?per_page=100')
    assert len(state['uploaded_assets'])==10
    for record in state['uploaded_assets']:
        item=next(r for r in remote if r['name']==record['name']);assert item['size']==record['size'] and item['state']=='uploaded'
        if item.get('digest'):assert item['digest']=='sha256:'+record['sha256']
    latest=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    draft=api(s,'GET',PREFIX+f'/releases/{rid}')
    body=draft['body']+f"\n\n环境依赖补充：固定的完整Motor/PatchCore依赖见[requirements.txt](https://github.com/{OWNER}/{NAME}/blob/{latest}/experiments/motor_unsup_20261205/requirements.txt)。先安装匹配的CUDA或CPU torch/torchvision，再安装该文件。当前交接分支最新提交为`{latest}`，与实验快照相比只补充了依赖安装说明。\n"
    release=api(s,'PATCH',PREFIX+f'/releases/{rid}',{'draft':False,'prerelease':True,'make_latest':'false','target_commitish':latest,'body':body})
    state['commit']=latest
    state['release_url']=release['html_url'];state['release_published']=not release['draft'];save(state)
    print('RELEASE_PUBLISHED',state['release_url'],'PR',state['pr_url'],flush=True)

def status(s):
    state=json.loads(STATE.read_text(encoding='utf-8'));checks=api(s,'GET',PREFIX+f"/commits/{state['commit']}/check-runs")
    print('CHECK_RUNS',json.dumps([{'name':r['name'],'status':r['status'],'conclusion':r['conclusion'],'url':r['html_url']} for r in checks.get('check_runs',[])],ensure_ascii=False),flush=True)
    release=api(s,'GET',PREFIX+f"/releases/{state['release_id']}");print('RELEASE_STATUS',release['draft'],release['html_url'],'ASSETS',len(release['assets']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['create','upload','publish','status']);args=p.parse_args()
    {'create':create,'upload':upload,'publish':publish,'status':status}[args.phase](session())
