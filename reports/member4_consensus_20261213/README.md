# LightShift-AD｜成员四完整实验交付

**日期：2026-12-13 · Ring 策略 B 与实物级配对统计 · 提交复算版**

## 1. 本次交付

本目录整合了第一折试运行、完整三折、C/D/F 对照、灯效应消融、Top-2 敏感性分析、逐件与逐灯输出、特征缓存、案例拼图、历史 Ring 配对统计、统计图、复算代码、报告补充章节和 PPT 文案。第一折试运行是复现记录，不重复计入三折评估。

| Ring 三折方法 | 误报/31 | 漏检/29 |
|---|---:|---:|
| C 分类 | 6 | 15 |
| D 共识 | 8 | 21 |
| F 等权融合 | 1 | 27 |
| D_raw 无灯校正 | 9 | 22 |
| C2 | 8 | 15 |
| D2 | 9 | 21 |
| F2 | 2 | 27 |

等权融合减少误报但新增12件漏检，未救回原有漏检；保留负结果。三折7种方法的缓存复算报警与原始输出一致。历史 Ring 单框与三框分别检出27/29、26/29件缺陷实物。全部为既有开发数据上的探索性分析。

## 2. 阅读与文件结构

| 路径 | 用途 |
|---|---|
| [REPORT.md](REPORT.md) | 实验报告补充正文、统计结论和限制 |
| [PPT_notes.md](PPT_notes.md) | 汇报页文案与讲稿 |
| [GROUP_MESSAGE.txt](GROUP_MESSAGE.txt) | 群内交接消息 |
| [protocol_00.txt](protocol_00.txt)、[protocol_01.txt](protocol_01.txt) | 组长原始任务协议 |
| [code/](code/) | 统计脚本、缓存复算及模型参考代码 |
| [statistics/](statistics/) | 统计主表、配对明细、审计、阈值、共享字段表 |
| [figures/](figures/) | 主结果及95% CI图 |
| [cases/](cases/) | 选取的案例拼图及索引 |
| [raw/member4_results_all/](raw/member4_results_all/) | 完整三折运行结果与NPZ特征 |
| [raw/member4_results_fold0/](raw/member4_results_fold0/) | 第一折独跑记录 |
| [external_assets_sha256.txt](external_assets_sha256.txt) | 原始大文件校验记录 |
| [SHA256SUMS.txt](SHA256SUMS.txt) | 本交付包内文件校验清单（不含自身） |

原始运行输出保留数值，仅 provenance.json 中本机绝对路径做过脱敏。参考推理脚本不是用户实际运行源文件。

## 3. 复算方法

在本目录执行（不需要 GPU、原始数据集或模型权重）：

```powershell
python -m pip install -r code/requirements.txt
python code/recompute.py
python code/check_cached_scores.py
```

上述脚本会重新生成统计输出；建议在副本运行以保留首次提交结果。原始像素推理参考脚本为 `code/run_consensus_reference.py`，需要原数据和冻结权重；实际执行版本尚未交接。fold1 最大概率复现误差0.034085，超过参考脚本0.02守卫，不得静默放宽或称完全复现。

## 4. 仓库归档与提交

本ZIP已经带有 `reports/member4_consensus_20261213/` 目录层级。解压到 LightShift-AD 根目录即可，不覆盖根目录 README 或其他实验文件。建议独立分支 `member4/consensus-paired-20261213`，通过PR交组长审查，归档位置尚需组长确认。

本完整包包含所有现有特征缓存与案例拼图，未包含原始数据集和模型权重。此前协作要求大型特征及原始资料外部保存；案例涉及数据集图像，公开仓库提交前应确认组长许可和数据授权。如不允许直接入Git，将 `*.npz`、案例PNG外部归档并保留校验记录；完整包仍可用于组内复算。不要提交整个工作区的其他改动。

```powershell
git status
git fetch origin
git switch -c member4/consensus-paired-20261213 origin/main
git add -- reports/member4_consensus_20261213
git diff --cached --stat
git commit -m "Add member4 consensus and paired statistics delivery"
git push -u origin member4/consensus-paired-20261213
```

确认工作区无冲突、素材获准归档后执行，再在 GitHub 创建PR。若分支已存在，切换已有分支即可。

## 5. 未完成及限制

- Motor 600图、专家200图的原始配对记录及逐次GPU测速未取得，报告仅列已核对汇总，未编造CI或p值。
- 策略 A 和成员三共享核对表尚未取得。
- fold1 推理复现误差原因及实际执行代码待核验；单灯才显露缺陷的物理可见性尚未确证。
- Motor 策略B扩展及一致性微调本轮未运行。
- 原10项实验 Word/PPT 原稿未提供，本包提供可合并的 Markdown 正文和汇报文案，而非合并后的总报告或完整PPT。

因此本包是**截至目前已有材料的完整归档**，不是所有实验均已完成或已通过独立验收的声明。
