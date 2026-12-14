"""Run a locked comparison. CPU replay and smoke outputs never count as GPU results."""
import argparse
import json
import os
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
import numpy as np
import torch
from ringdata import (ROOT, META, ARMS, FOLDS, SEEDS, STEPS, BATCH, SIDE, read, write, table, tmp,
                      check_data, require, digest, plan, fingerprint)
from engine import (device_info, fit_file, setup, predict, train_one, timing, smoke_test, release)
from metrics import analyze, verify_history, compare


def verify():
    manifest=ROOT/"INPUT_SHA256.txt"
    for row in manifest.read_text(encoding="utf-8-sig").splitlines():
        expected,name=row.split("  ",1)
        p=ROOT/name
        require(p.is_file() and digest(p)==expected,f"Missing/changed {name}. Extract the FULL ZIP again.")
    audit=check_data()
    audit["manifest_sha256"]=digest(manifest)
    print("Input verified",audit,flush=True)
    return audit


def experiment(out,device):
    audit=verify()
    env=device_info(device)
    print("Runtime",env,flush=True)
    lock=dict(inputs=audit,runtime=env,arms=list(ARMS),seeds=list(SEEDS),steps=STEPS,
              side=SIDE,batch=BATCH,loss_side=32,folds=FOLDS)
    if (out/"lock.json").exists():
        require(read(out/"lock.json")==lock,"Environment or source changed. Start a new --out directory.")
    else:
        require(not (out/"models").exists(),"Existing checkpoints lack a lock.json")
        write(out/"lock.json",lock)
    return lock


def report(out,rows,pairs):
    lines=["# Ring A000 分割对照实测", "",
           "下表只比较本次四组从零训练的模型。验证组已用于过往研究，属于内部复核。采用视角标签。","",
           "主要指标为缺陷件像素 AP 的算术平均。每件用全部像素评分，正常件由 FP 单独反映。","",
           "|样本|模型|平均像素 AP|报警且框对至少一处|匹配区域|FP / FN|折均 AUROC|单模型参数|前向中位数 ms|",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows,key=lambda x:x["split"],reverse=True):
        lines.append(f"|{r['split']}|{r['arm']}|{r['positive_macro_AP']:.4f}|"
                     f"{r['alarmed_localized']}/{r['positive']}|{r['matched']}/{r['gt']}|"
                     f"{r['fp']} / {r['fn']}|{r['mean_fold_auc']:.4f}|{r['parameters']:,}|"
                     f"{r['forward_ms_median']:.3f}|")
    lines += ["", "## 实物配对差值", "",
              "左减右。区间按缺陷实物重采样，不含重新拟合带来的波动。校验组只有 9 件缺陷件。","",
              "|样本|左|右|平均 AP 差|95% 描述性区间|新增定位件 / 失去定位件|",
              "|---|---|---|---:|---:|---:|"]
    for r in pairs:
        lines.append(f"|{r['split']}|{r['left']}|{r['right']}|{r['mean_delta_AP']:+.4f}|"
                     f"[{r['bootstrap025']:+.4f}, {r['bootstrap975']:+.4f}]|"
                     f"{r['gained_alarm_match']} / {r['lost_alarm_match']}|")
    lines += ["", "dev 为 60 件三折折外结果，validation 为另 20 件三折投票，不能合并。",
              "速度仅为同机单模型、预处理后 batch 1 的 GPU 前向，不含读图、预处理、九模型集成和后处理。",
              "正式比较限定在同预算、同输入格式和标注的实现。不得据此宣称超越公开榜单。",
              "请对照 summary.csv、paired_by_object.csv、analysis/ 下逐件记录与异常标记一同解读。"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def bundle(out):
    target=out/"return"
    target.mkdir(exist_ok=True)
    slim=[p for p in out.rglob("*") if p.is_file() and target not in p.parents
          and p.suffix in {".json",".csv",".md",".txt",".log"}]
    buckets={"ring_results.zip":slim}
    for f in range(3):
        parts=sorted((out/"models").glob(f"*/f{f}_s*.pt"))+sorted((out/"maps").glob(f"*/f{f}_*.npy"))
        require(len(parts)==len(ARMS)*(3+40),"Unexpected weights/heatmaps")
        buckets[f"f{f}_weights_maps.zip"]=parts
    hashes=[]
    for name,files in buckets.items():
        p=target/name
        with ZipFile(tmp(p),"w",compression=ZIP_STORED,allowZip64=True) as z:
            for source in sorted(files):
                z.write(source,source.relative_to(out).as_posix(),
                        compress_type=ZIP_DEFLATED if name=="ring_results.zip" else ZIP_STORED)
            if name=="ring_results.zip":
                for src in sorted(ROOT.glob("*.py"))+[ROOT/"INPUT_SHA256.txt",ROOT/"README.md",ROOT/"PROTOCOL.md"]:
                    z.write(src,"source/"+src.name,compress_type=ZIP_DEFLATED)
                for src in sorted(META.glob("*.json")):
                    z.write(src,"source/meta/"+src.name,compress_type=ZIP_DEFLATED)
        tmp(p).replace(p)
        hashes.append(f"{digest(p)}  {name}")
    (target/"SHA256SUMS.txt").write_text("\n".join(hashes)+"\n",encoding="ascii",newline="\n")
    print("COMPLETE",target.resolve(),flush=True)


def finish(out):
    missing=[f"{a} f{f} s{s}" for a in ARMS for f in range(3) for s in SEEDS
             if not all(t.exists() for t in (fit_file(out,a,f,s),fit_file(out,a,f,s).with_suffix(".json")))]
    require(not missing,"Not ready. Missing training jobs: "+", ".join(missing))
    summaries=[]
    detail={}
    for a in ARMS:
        for f in range(3):
            predict(out,a,f,"cuda")
            release()
        stats,detail[a]=analyze(out,a)
        performance=timing(out,a,"cuda")
        histories=[read(fit_file(out,a,f,s).with_suffix(".json")) for f in range(3) for s in SEEDS]
        require(len({h["parameters"] for h in histories})==1,"Parameters")
        for r in stats:
            r.update(parameters=histories[0]["parameters"],
                     max_train_mib=max(v["train_peak_mib"] for v in histories),**performance)
            summaries.append(r)
    pairs=compare(out,detail)
    table(out/"summary.csv",summaries)
    report(out,summaries,pairs)
    write(out/"completed.json",dict(models=36,steps_per_model=STEPS,assessed_specimens=80,
                                    timestamp_utc=datetime.now(timezone.utc).isoformat()))
    bundle(out)


class Mirror:
    def __init__(self,original,log):
        self.original,self.log=original,log

    def write(self,s):
        self.log.write(s)
        self.log.flush()
        return self.original.write(s)

    def flush(self):
        self.original.flush()
        self.log.flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","smoke","reference","all","train","finish"),nargs="?",default="all")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda",help="smoke only. Formal experiment requires CUDA.")
    parser.add_argument("--out",type=Path,default=ROOT/"runs")
    parser.add_argument("--fold",type=int,choices=range(3),help="train only")
    args=parser.parse_args()
    if args.fold is not None and args.mode!="train":
        parser.error("--fold is only available with train")
    if args.mode in ("all","finish","train") and args.device!="cuda":
        parser.error("No formal CPU runs. Use smoke --device cpu or reference.")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.mode in ("reference","check","smoke"):
        out=out/(args.mode+"_"+args.device if args.mode=="smoke" else args.mode)
        out.mkdir(parents=True,exist_ok=True)
    else:
        out=out/"official"
        out.mkdir(parents=True,exist_ok=True)
    with (out/"run.log").open("a",encoding="utf-8",buffering=1) as log:
        oldout,olderr=sys.stdout,sys.stderr
        sys.stdout,sys.stderr=Mirror(oldout,log),Mirror(olderr,log)
        try:
            print(datetime.now(timezone.utc).isoformat(),"mode",args.mode,"fold",args.fold,flush=True)
            setup()
            if args.mode=="check":
                audit=verify()
                for f in range(3):
                    for s in SEEDS:
                        require(fingerprint(plan(f,s))==read(META/"plans.json")[f"f{f}_s{s}"],"Sampler mismatch")
                write(out/"checked.json",audit)
                print("CHECK OK. All nine training plans verified.")
            elif args.mode=="smoke":
                verify()
                write(out/"smoke.json",dict(environment=device_info(args.device),trials=smoke_test(args.device)))
                print("SMOKE OK. No trained checkpoints produced.")
            elif args.mode=="reference":
                verify()
                for f in range(3):
                    predict(out,"ours10",f,"cpu",True)
                stats,_=analyze(out,"ours10")
                write(out/"replay.json",dict(measured=stats,differences=verify_history(stats)))
                print("REFERENCE OK. This only verifies the historical CPU results.")
            else:
                experiment(out,"cuda")
                if args.mode!="finish":
                    if not (out/"gpu_smoke.json").exists():
                        write(out/"gpu_smoke.json",smoke_test("cuda"))
                        release()
                    for f in range(3) if args.fold is None else [args.fold]:
                        for s in SEEDS:
                            for arm in ARMS:
                                train_one(out,arm,f,s,"cuda")
                if args.mode in ("all","finish"):
                    finish(out)
                else:
                    print("Training stage complete. Use all for remaining jobs and evaluation.")
        except Exception:
            traceback.print_exc()
            return 1
        finally:
            sys.stdout,sys.stderr=oldout,olderr
    return 0


if __name__=="__main__":
    sys.exit(main())
