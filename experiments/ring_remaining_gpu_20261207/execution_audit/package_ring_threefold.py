"""Assemble new model outputs and frozen historical evidence into one handoff."""
from pathlib import Path
import csv,hashlib,html,json,shutil,subprocess,sys,zipfile
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from report_ring_threefold import report_text

BASE=Path(__file__).resolve().parent;S=BASE/'ring_remaining_20261207'
DEST=BASE/'交接文件夹_20261207_Ring三折_后两折GPU与完整汇总'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def cp(p,q):q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
def main():
    assert load(S/'audit/final_verification.json')['original_input_files_unchanged']
    assert not DEST.exists();DEST.mkdir()
    data=load(S/'analysis/threefold_results.json');base=BASE/'ring_fold0_20261206/input'
    text=report_text();(DEST/'README.md').write_text(text,encoding='utf-8');(S/'REPORT.md').write_text(text,encoding='utf-8')
    for folder in ['audit','analysis','logs']:shutil.copytree(S/folder,DEST/folder)
    for name in ['protocol_frozen.json','protocol_addendum_same_session.json']:cp(S/name,DEST/name)
    cp(S/'ring_folds1_2_gpu.zip',DEST/'input/ring_folds1_2_gpu.zip')
    for name in ['run_remaining.py','先读.txt']:cp(S/'run'/name,DEST/'run'/name)
    for fold in [1,2]:
        root=S/f'run/fold{fold}'
        for p in root.rglob('*'):
            if not p.is_file():continue
            rel=p.relative_to(root)
            if any(v in rel.parts for v in ['data','weights','__pycache__']):continue
            cp(p,DEST/'run'/f'fold{fold}'/rel)
    cp(base/'weights/resnet18-f37072fd.pth',DEST/'shared/weights/resnet18-f37072fd.pth')
    for folder in ['fold0_initial','fold0_local','fold0_timing']:
        for p in (base/folder).rglob('*'):
            if p.is_file() and p.suffix in ['.csv','.json']:cp(p,DEST/'historical_fold0'/folder/p.relative_to(base/folder))
    cp(base/'Ring_fold0.csv',DEST/'historical_fold0/Ring_fold0.csv')
    for name in ['preflight.json','final_model_verification.json','supplied_initial_audit.json','frozen_files_sha256.json']:
        cp(BASE/'ring_fold0_20261206/audit'/name,DEST/'historical_fold0/audit'/name)
    for p in (S/'same_session/fold0/fold0_timing').rglob('*'):
        if p.is_file() and p.suffix in ['.json','.csv']:cp(p,DEST/'same_session_fold0/fold0_timing'/p.relative_to(S/'same_session/fold0/fold0_timing'))
    scripts=['prepare_ring_remaining.py','ring_remaining_stage.py','run_ring_remaining_observed.py','analyze_ring_threefold.py','verify_ring_remaining.py','report_ring_threefold.py','package_ring_threefold.py','guarded_ring_worker.py','retime_frozen_ring_fold0.py','finish_ring_remaining.py']
    for name in scripts:cp(BASE/name,DEST/'execution_scripts'/name)
    cp(BASE/'reproduce_ring_remaining.py',DEST/'reproduce_ring_remaining.py')
    for name in ['ring_remaining_prepare.log','ring_remaining_run.log','ring_remaining_finalize.log']:
        if (BASE/name).exists():cp(BASE/name,DEST/'logs'/name)
    env={'python':sys.version,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(0),'float32_matmul_precision':torch.get_float32_matmul_precision(),'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'source_initial_threads':4,'observer_default_other_stage_threads':6}
    (DEST/'audit/environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    (DEST/'audit/pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    (DEST/'audit/nvidia_smi.csv').write_text(subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,power.limit','--format=csv'],text=True),encoding='utf-8')
    # Up to two illustrative images per fold/category; all600 numeric rows remain.
    cards=[];index=[]
    for fold in range(3):
        root=base if fold==0 else S/f'run/fold{fold}'
        with (root/f'fold{fold}_local/paired_200.csv').open() as f:rr=list(csv.DictReader(f))
        pred={r['path']:r for r in load(root/f'fold{fold}_timing/B1/predictions.json')}
        groups={'selected_miss_not_recovered':[],'recovered':[],'new_FP':[],'unselected_miss':[]}
        for row in rr:
            p=pred[row['img_path']];label=int(row['image_anomaly'])
            if label and not p['initial_alarm']:
                cat='recovered' if p['final_alarm'] else ('selected_miss_not_recovered' if p['review'] else 'unselected_miss')
                groups[cat].append(row)
            elif not label and not p['initial_alarm'] and p['final_alarm']:groups['new_FP'].append(row)
        for cat,items in groups.items():
            for row in items[:2]:
                p=pred[row['img_path']];filename=f"fold{fold}__"+row['img_path'].replace('/','__')
                cp(base/'data'/row['img_path'],DEST/'case_images'/filename)
                with Image.open(base/'data'/row['img_path']) as im:w,h=im.size
                svg=f'<svg viewBox="0 0 {w} {h}"><image href="case_images/{html.escape(filename)}" width="{w}" height="{h}"/>'
                for key,color in [('candidate','#ff524c'),('crop_window','#48bcff')]:
                    if p[key]:
                        x,y,X,Y=p[key];svg+=f'<rect x="{x}" y="{y}" width="{X-x}" height="{Y-y}" fill="none" stroke="{color}" stroke-width="5"/>'
                if row['mask_path']:
                    with Image.open(base/'data'/row['mask_path']) as im:mask=np.asarray(im.convert('L'))>=128
                    comp,_=ndimage.label(mask,structure=np.ones((3,3)))
                    for yy,xx in ndimage.find_objects(comp):svg+=f'<rect x="{xx.start}" y="{yy.start}" width="{xx.stop-xx.start}" height="{yy.stop-yy.start}" fill="none" stroke="#62e378" stroke-width="3"/>'
                svg+='</svg>'
                caption=f"fold{fold} {cat} | {row['img_path']} | label={label} | A={p['initial_alarm']} review={p['review']} B={p['final_alarm']} score={p['crop_score']}"
                cards.append('<article>'+svg+'<p>'+html.escape(caption)+'</p></article>')
                index.append({'fold':fold,'category':cat,'img_path':row['img_path'],'file':filename})
    (DEST/'cases.html').write_text('<!doctype html><meta charset="utf-8"><title>Ring三折案例</title><style>body{font:16px system-ui;margin:24px;background:#f5f6f8}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:20px}article{background:white;padding:12px}svg{width:100%;height:auto}p{overflow-wrap:anywhere}</style><h1>Ring三折事后案例</h1><p>红框：GPU B1预测第一框；蓝框：实际low裁块窗口；绿框：评估GT连通组件，仅事后画出，未参与训练/选图。每折每类最多两图；600图数值结果全部保留，展示图不是新样本。</p><main>'+''.join(cards)+'</main>',encoding='utf-8')
    (DEST/'analysis/case_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
    a=data['pooled_offline']['A'];b=data['pooled_offline']['B']
    message='Jemma和Codex：Ring后两折已按bb3eb14的原方案完成，第一折历史冻结，三折完整汇总和模型/原始输出已交接。\n'
    for result in data['folds']:
        o=result['offline'];c=o['changes'];p=result['performance'];fold=result['fold']
        message+=f"第{fold+1}折(fold{fold})正常/缺陷{o['A']['normal']}/{o['A']['defect']}：初检FP{o['A']['FP']}/FN{o['A']['FN']}，{c['selected_initial_misses']}/{c['initial_misses']}张漏检入选；救回{len(c['recovered_images'])}张、涉及{len(c['recovered_objects'])}个实物，新增{len(c['new_FP_images'])}张误报；最终FP{o['B']['FP']}/FN{o['B']['FN']}，A/B均摊{p['A']['milliseconds_per_input']['mean']:.2f}/{p['B']['milliseconds_per_input']['mean']:.2f}ms每图。\n"
    message+=f"三折600图实际正常310/缺陷290，汇总FP{a['FP']}/FN{a['FN']}→FP{b['FP']}/FN{b['FN']}。请先读README、analysis/threefold_summary.csv、paired_600.csv、by_object.csv、selected_miss_crop_diagnostics.csv，再区分选图覆盖、候选裁块覆盖、复核分类三个限制。GPU实际重算的报警/路由差异和18次原始计时另存，不能把批次均摊当在线单张响应。\n"
    message+='原图未做亮度增强，后两折各自从ImageNet独立训练；本轮fit/val/held读取守卫与哈希审计、原代码/旧fold0成果完整核验随包。全部600图已有项目观察历史，是开发三折，不是新盲测；请保留负例，不在这600图上继续挑种子/阈值后改称独立验证。GitHub精确下载和代码入口见发布说明。\n'
    (DEST/'给Jemma和Codex.txt').write_text(message,encoding='utf-8')
    files={str(p.relative_to(DEST)).replace('\\','/'):sha(p) for p in DEST.rglob('*') if p.is_file()}
    (DEST/'SHA256SUMS.json').write_text(json.dumps(files,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=DEST.with_suffix('.zip');assert not archive.exists()
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in DEST.rglob('*'):
            if p.is_file():z.write(p,str(p.relative_to(DEST)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    digest=sha(archive);archive.with_suffix('.zip.sha256.txt').write_text(digest+'  '+archive.name+'\n',encoding='utf-8')
    (S/'handoff_qa.json').write_text(json.dumps({'directory':str(DEST),'archive':str(archive),'bytes':archive.stat().st_size,'sha256':digest,'case_images':len(index),'files':len(files)+1,'zip_crc':'passed'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('THREEFOLD_HANDOFF_COMPLETE',archive.stat().st_size,digest,flush=True)

if __name__=='__main__':main()
