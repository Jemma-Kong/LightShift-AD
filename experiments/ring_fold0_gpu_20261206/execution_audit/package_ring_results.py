"""Assemble a local, verifiable Ring handoff after all experiments finish."""
from pathlib import Path
import csv,hashlib,html,json,shutil,statistics,zipfile

BASE=Path(__file__).resolve().parent;S=BASE/'ring_fold0_20261206'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
root=Path(load(S/'audit/preflight.json')['root']);result=load(S/'analysis/results.json');a=result['offline']['A'];b=result['offline']['B'];change=result['offline']['changes'];perf=result['performance']
assert all(load(S/'analysis/independent_verification.json').values())
assert load(S/'audit/final_model_verification.json')['training_audit_guards_passed']
dest=BASE/'交接文件夹_20261206_Ring第一折_局部复查与GPU测速'
assert not dest.exists();dest.mkdir()
def copy(src,target):target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
study=dest/'study';study.mkdir()
for p in root.iterdir():
    if p.is_file():copy(p,study/p.name)
for folder in ['fold0_initial','weights','fold0_local','fold0_timing']:
    shutil.copytree(root/folder,study/folder)
for folder in ['audit','analysis']:
    shutil.copytree(S/folder,dest/folder)
for name in ['input_provenance.json','protocol_frozen.json']:copy(S/name,dest/name)
for name in ['download_ring_handoff.py','github_publication.py','ring_preflight.py','ring_initial_audit.py','run_ring_audited.py','run_ring_timing_guarded.py','guarded_ring_worker.py','analyze_ring_results.py','verify_ring_models.py','package_ring_results.py','finish_ring_pipeline.py']:
    copy(BASE/name,dest/'execution_scripts'/name)
copy(BASE/'reproduce_ring.py',dest/'reproduce_ring.py')
for name in ['ring_download.log','ring_download_retry.log','ring_download_lfs.log','ring_download_chunks.log','ring_download_chunks_retry.log','ring_preflight.log','ring_initial_audit.log','ring_training.log','ring_timing.log','ring_analysis.log','ring_model_verification.log','ring_model_verification_retry.log','ring_finish.log']:
    if (BASE/name).exists():copy(BASE/name,dest/'logs'/name)
def row(name,m):return f"|{name}|{m['FP']}/100 = {m['FPR']:.0%}|{m['FN']}/100 = {m['FNR']:.0%}|{m['recall']:.0%}|{m['precision']:.2%}|"
table='|评估路径|正常误报|缺陷漏检|缺陷召回|报警精确率|\n|---|---:|---:|---:|---:|\n'+row('冻结 CPU 初检 A',a)+'\n'+row('冻结 CPU 路由 + GPU 局部复查 B',b)+'\n'
for arm in 'AB':
    for rep in [1,2,3]:
        rr=next(r for r in result['runtime'] if r['arm']==arm and r['repeat']==rep)
        table+=row(f'真实 GPU 运行 {arm}{rep}',rr['metrics'])+'\n'
timing_table='|GPU 路径（三次）|平均 ms/输入图 ± SD|吞吐 图/s|200 图一批 s|峰值已分配 MiB|峰值保留 MiB|\n|---|---:|---:|---:|---:|---:|\n'
for arm in 'AB':
    t=perf[arm];timing_table+=f"|{arm}|{t['milliseconds_per_input']['mean']:.3f} ± {t['milliseconds_per_input']['sample_sd']:.3f}|{t['throughput_images_per_second']['mean']:.2f}|{t['batch_seconds']['mean']:.3f}|{t['peak_allocated_bytes']['mean']/2**20:.2f}|{t['peak_reserved_bytes']['mean']/2**20:.2f}|\n"
train=load(S/'audit/training_audit.json');head=load(S/'audit/supplied_initial_audit.json')
if b['FN']>=a['FN'] and b['FP']>a['FP']:
    interpretation='本折复查没有增加缺陷检出，还新增正常误报，固定流程没有显示正收益。'
else:
    interpretation='应结合误报、漏检和实物数量同时判断收益，不能仅比较缺陷召回。'
with (root/'fold0_local/paired_200.csv').open() as f:paired_rows=list(csv.DictReader(f))
selected_misses=[r for r in paired_rows if r['image_anomaly']=='1' and r['initial_alarm']=='0' and r['review']=='1']
failure_scores='；'.join(f"{r['img_path']}：{float(r['crop_score']):.9f}" for r in selected_misses)
report=f'''# Ring 第一折：局部复查与真实 GPU 测速

本轮为固定开发实验。留出集200张：正常100张、缺陷100张，来自20个实物；每实物10种光照。冻结初检误报{a['FP']}张、漏检{a['FN']}张，追加局部复查后误报{b['FP']}张、漏检{b['FN']}张。

## 任务思路与执行策略

验证在 Motor 上开发的“224初检 + 对20%输入进行448定位与低分辨率裁块复核”规则能否在 Ring 上复用。使用 Ring 自己的训练实物训练模型，迁移的是流程和选图规则。种子、12轮训练、阈值规则及40张复查预算全部沿用交接包，并在运行前写入 protocol_frozen.json；没有根据本轮留出表现修改。

1. 验证原包SHA256、全部ZIP CRC和649项包内哈希，核对源码与1936e74提交（文本允许换行差异）。Release附件当时仍是starter/404，改从handoff/ring-fold0-complete分支341b7c8的Git LFS取得同哈希文件。
2. 核对实物隔离：fit32个/320张、val8个/80张、held20个/200张。fit按image_anomaly为正常170、缺陷150；不可辨的3张缺陷图按原脚本排除定位器训练，实际317张。
3. 保留原CPU初检及其阈值0.4166110157966614。其检查点记录的训练/验证行号与清单一致，训练320张、验证80张，执行{{head['epochs_run']}}轮。其历史执行来自提供方；本轮没有重新训练或实时监控那次CPU训练。
4. 按原脚本训练448 FasterRCNN（ResNet18-FPN128），seed42，AdamW lr0.0002，batch2，12轮，共1908步、3804次训练图读取。训练仅用fit框/图；全部BN处于eval。裁块头用固定ImageNet ResNet18的96px特征和LogisticRegression(C=1)，正样本GT框及同光照正常实物同位置，低分辨率/原图两种裁块共同拟合；实际复核只用预测第一框的低分辨率裁块。
5. 复核阈值为40张验证正常图的最高分：{result['offline']['crop_threshold']:.12g}，使用严格大于。阈值、模型哈希在首次留出复核前记录。选择初检放行图中0.75×分数秩+0.25×中央暗度秩前40张，最终报警为初检OR复核，无法撤销初检误报。
6. 原始run_gpu.py和ring_local.py保持不变，用旁路读取/优化步检查执行。训练记录同步会影响训练耗时，不作为部署测速。随后独立执行原time_ring.py：A/B各3个新进程，顺序AB、BA、AB；每个进程完整预热一批，再测量一批，逐图从PNG重新解码、真实GPU前向，并独立记录所有输出。读取保护仅准模型、源码、配置及200条图像路径，拒绝GT、掩膜或参考分数；保护自身开销计入时间。

## 图片层面结果

{table}
离线固定路由选择了10张初检漏检中的2张，最好只能把漏检降到8张。10张漏检均来自scratch_1_026的10种光照；本次找回{len(change['recovered_images'])}张，涉及{len(change['recovered_objects'])}个实物；新增误报{len(change['new_FP_images'])}张，涉及{len(change['new_FP_objects'])}个实物。详细路径见analysis/results.json、paired_offline_and_gpu_200.csv和by_object.csv。

{interpretation}初检原有49%的正常误报率，追加报警结构无法降低它。两张入选漏检的复核分数为：{failure_scores}；判定阈值为{result['offline']['crop_threshold']:.9f}。这是选图覆盖与条件复核两个阶段都应记录的结果；不在此留出集上改阈值重评。

两种评估口径分开保存：离线表复用CPU初检与固定路由；测速过程从原始像素重新计算GPU初检分数、中央亮度、排名与最终报警。分数、初检决策、选图集合、最终报警的差异逐次列于analysis/results.json及study/fold0_timing/comparison.json；不以参考分数替代实时网络。

## 测速

{timing_table}
B/A平均墙钟耗时比{perf['B_over_A_walltime_ratio']:.3f}。硬件RTX5070 Laptop8GB，torch2.11.0+cu130，batch1，6个CPU线程。原图1024×1024，初检224、定位器448、裁块96。A每测量批读200次PNG，B读240次并执行40次定位器；裁块编码次数见每次timing.json。

ms/输入图是200张一批的总耗时除以200，不是在线单张响应时间。B需等待整批初检结束才能排名复查；final_ready及P95见逐图表。模型加载、CUDA上下文初始化、完整预热与报告序列化不在主计时内，另有记录。OS文件缓存未清空；重复的是同一200张图，不能当作600张独立评估样本。峰值已分配/保留为PyTorch值，不含系统/桌面显存；计时前reset_peak_memory_stats，已驻留模型包含在峰值中。

## 数据隔离与证据边界

三个角色实物不重叠，跨角色PNG字节哈希与解码后RGB像素哈希均无完全重复。本轮实时守卫确认：GT掩膜仅用于fit框、梯度更新仅fit、裁块训练仅fit、阈值仅val正常、held复核在阈值冻结后且只访问选中图；保留模型与输入SHA256、每步损失、读取计数。训练后逐项比对了冻结骨干和全部BN统计量，保持官方ImageNet原值。六次部署进程没有读取GT/掩膜/参考分数。

初检源码将全部图像经过eval模式固定骨干提特征，梯度更新只索引fit，选权重/阈值只索引val。已核验检查点分区元数据，但不能据此独立证明历史运行的每一次读取。初始化使用官方ImageNet预训练；没有逐张检索其原训练图，不能宣称绝对不存在预训练来源重合。该Ring留出初检成绩在本轮前已被提供方观察，属于单折开发验证；按实物分组且只有10个缺陷实物，图片相关性高，不能单独证明跨零件普适性。

## 文件与独立复跑

- study/：原始代码、两份划分清单、CPU初检头、ImageNet权重、新训练detector.pt和crop_head.npz、完整离线/测速原始结果。
- audit/：输入/训练/运行读取守卫、原始及最终哈希、环境版本；analysis/：独立复算与200张逐图对照；logs/：含早期下载404、被停止的流式下载以及最终成功分块下载，不隐藏失败历史。
- cases.html及case_images/：离线漏检、找回/新增误报和少量原始误报图片，供人工查阅；case选择发生在全部模型/阈值冻结后，不反馈训练。
- 原图/掩膜未再次复制进本结果包，600张原图和29张掩膜在原始ring_fold0_gpu_handoff.zip中（SHA256见input_provenance.json）。按原数据许可使用。
- 新目录独立复跑：python reproduce_ring.py --input-zip 原始ZIP路径 --out 新目录。脚本核验SHA256/CRC，再运行原始run_gpu.py与time_ring.py；选择与pip_freeze相容的CUDA环境。原始包可从https://github.com/Jemma-Kong/LightShift-AD/tree/handoff/ring-fold0-complete/handoff 取得。若自行使用study/，应先补齐原图data/，并在新目录执行，防止脚本静默复用已有检测器或测速记录。

本结果包先本地交接，尚未将本轮结果上传GitHub。
'''.replace("{head['epochs_run']}",str(head['epochs_run']))
(dest/'README.md').write_text(report,encoding='utf-8')
selected=set(change['recovered_images']+change['new_FP_images'])
with (root/'fold0_local/paired_200.csv').open() as f:ref=list(csv.DictReader(f))
selected.update(r['img_path'] for r in ref if r['image_anomaly']=='1' and r['initial_alarm']=='0')
selected.update([r['img_path'] for r in ref if r['image_anomaly']=='0' and r['initial_alarm']=='1'][:3])
cards=[]
gpu_cases={r['path']:r for r in load(root/'fold0_timing/B1/predictions.json')}
dimensions={r['img_path']:r['dimensions'] for r in load(S/'audit/data_hashes.json')}
for r in ref:
    if r['img_path'] not in selected:continue
    filename=r['img_path'].replace('/','__');copy(root/'data'/r['img_path'],dest/'case_images'/filename)
    caption=f"{r['img_path']} | label={r['image_anomaly']} | A={r['initial_alarm']} | review={r['review']} | B={r['final_alarm']}"
    g=gpu_cases[r['img_path']];w,h=dimensions[r['img_path']]
    picture=f'<svg viewBox="0 0 {w} {h}"><image href="case_images/{html.escape(filename)}" width="{w}" height="{h}"/>'
    for key,color in [('candidate','#ff524c'),('crop_window','#48bcff')]:
        if g[key]:
            x,y,X,Y=g[key];picture+=f'<rect x="{x}" y="{y}" width="{X-x}" height="{Y-y}" fill="none" stroke="{color}" stroke-width="5"/>'
    picture+='</svg>'
    caption+=f" | GPU B1={g['final_alarm']} | crop_score={g['crop_score']}"
    cards.append(f'<article>{picture}<p>{html.escape(caption)}</p></article>')
(dest/'cases.html').write_text('<!doctype html><meta charset="utf-8"><title>Ring cases</title><style>body{font:16px system-ui;margin:24px;background:#f4f5f8}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:20px}article{background:white;padding:12px}svg{width:100%;height:auto;display:block}p{overflow-wrap:anywhere}</style><h1>Ring 留出案例（冻结路由及GPU B1）</h1><p>训练完成后选出的描述性案例，不能用于调参。红框为GPU B1预测第一框，蓝框为其实际裁块窗口，均非GT框；未复查图不画框。原图与标签/初检/复查/最终报警并列；十张漏检是同一实物。</p><main>'+''.join(cards)+'</main>',encoding='utf-8')
jemma=f'''Jemma和Codex：Ring第一折GPU实验及A/B各三次实测已完成，完整本地交接见本目录README.md。
同200张留出图（正常100/缺陷100），冻结初检FP{a['FP']}/FN{a['FN']}，固定CPU路由+GPU局部复查FP{b['FP']}/FN{b['FN']}。找回{len(change['recovered_images'])}张，涉及{len(change['recovered_objects'])}个实物；新增FP{len(change['new_FP_images'])}张。10张初检漏检来自同一划伤实物；40张复查中只覆盖其中2张，因此该固定路由理论最多找回2张。初检已有49%正常误报率，追加报警结构无法降低原有误报，请勿据此认定可以部署。请结合实际GPU重算路由的逐次差异阅读，离线表和实时输出都保留了。
真实GPU A/B均值分别{perf['A']['milliseconds_per_input']['mean']:.3f}/{perf['B']['milliseconds_per_input']['mean']:.3f}ms/输入图；这是200张一批摊销时间，B排名需整批等待。它验证的是Ring重新训练后的策略复用，属于单折开发评估。请先阅读analysis/results.json、metrics.csv、paired_offline_and_gpu_200.csv、by_object.csv和数据隔离证据，再决定下一轮方案；不要在这200张上继续挑种子/阈值后称作独立盲测。
本包包含原代码、CPU初检和新模型、全部原始预测/计时、运行日志、环境与哈希，原图沿用同哈希908MB输入ZIP。当前仅本地交接，本轮结果尚未上传仓库。
'''
(dest/'给Jemma和Codex.txt').write_text(jemma,encoding='utf-8')
hashes={str(p.relative_to(dest)).replace('\\','/'):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in dest.rglob('*') if p.is_file()}
(dest/'SHA256SUMS.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf-8')
archive=dest.with_suffix('.zip');assert not archive.exists()
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in dest.rglob('*'):
        if p.is_file():z.write(p,str(p.relative_to(dest)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
digest=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()
archive.with_suffix('.zip.sha256.txt').write_text(f'{digest}  {archive.name}\n',encoding='utf-8')
print('HANDOFF_COMPLETE',dest,archive.stat().st_size,digest,flush=True)
