# 欠曝图局部增强｜开发、检查与跨类别验证

**冻结原图 A 为当前首选。** 清晰度增强在 sheet_metal 开发组错过的 10 件中救回 2 件，未新增正常件误报。冻结后，同类检查组和 vial 跨类别检查组均未复现新增检出。局部提亮使更多缺陷图报警，但同时触发正常件误报，且救回图的热图峰值没有命中真实缺陷。

## 主结果

表中为「检出缺陷件 / 误报正常件」。每个实物在该表中只有一张欠曝图。

| 样本 | 原图 A | 整图提亮 | 局部提亮 | 整图清晰度 | 局部清晰度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| sheet_metal 开发（11 缺陷、3 正常） | 1 / 0 | 1 / 0 | 8 / 2 | 3 / 0 | 3 / 0 |
| sheet_metal 检查（4 缺陷、1 正常） | 0 / 0 | 0 / 0 | 2 / 0 | 0 / 0 | 0 / 0 |
| vial 跨类别检查（4 缺陷、2 正常） | 3 / 0 | 2 / 0 | 3 / 0 | 3 / 0 | 3 / 0 |

## 机制与反例

- 开发组两种清晰度增强救回同一组实物，即 `bad/004` 和 `bad/014`。两件增强后的热图峰值都在缺陷外。`bad/004` 是原先在常规光检出、在欠曝漏掉的唯一开发样本。
- 局部提亮在开发组救回 7 件，峰值命中 **0/7**，同时使 `good/002` 和 `good/003` 报警。同类检查组把 `bad/000` 和 `bad/002` 从漏检转为报警，峰值命中 **0/2**。两件的选窗只覆盖 0% 和约 7.65% 的真实缺陷区域。检查组只有 1 个正常件，对误报的外推有限。
- vial 检查组的 4 件缺陷均与选窗有交集，覆盖率约为 70.65% 至 100%。仍未新增检出。原图漏检的 `bad/009` 即使选窗覆盖约 97.21% 也未过阈值，说明只改善选窗不足以解决这件样本。整图提亮反而使 `bad/011` 从报警变为漏检。

## 设计、口径与复跑

使用成员三 v4 预先按实物划分的公开探索数据。开发组决定候选和参数，检查组只复跑冻结配置。两类均用原 PatchCore 特征库与各自的 A0 阈值，分数严格大于才报警。sheet_metal 阈值为 2.025040719391757，vial 阈值为 2.6982546399248517。只变换清单标为欠曝的图，其余图直接沿用原图分数。原图复跑分数与缓存的最大绝对差分别为 2.38×10⁻⁶、9.54×10⁻⁷、4.77×10⁻⁷，25 个欠曝样本报警一致。

同一原图热图的最高均值 64×64 候选窗用于两种局部处理，步长 16，边缘 8 像素渐变。Gamma 固定 0.7。清晰度为反遮罩锐化，Gaussian σ=1.2、系数 0.6。两类零件的搜索范围从各自正常件外形确定，真值掩膜仅事后使用。sheet_metal 检查组一件同名正常图曾误存到缺陷图路径，原图分数校验及时发现。按完整缺陷路径重下载后才纳入推理，最终文件哈希列于 `provenance.json`。

源图与掩膜使用 [MVTec AD 2 Kaggle 镜像](https://www.kaggle.com/datasets/zaidenthiha/mvtec-ad-2-dataset)，文件路径和哈希见 `provenance.json`。输入根目录应直接包含 `sheet_metal/` 和 `vial/`。使用 Anomalib 2.2.0 和兼容的 PyTorch、Torchvision、SciPy、Pillow。模型库路径用实际原文件替换，程序会核对原库 SHA-256。

```powershell
python run_dark_local.py --cache v4_cache.zip --images DATA_ROOT --bank SHEET_METAL_BANK --category sheet_metal --split development --roi 24 0 232 256 --out sheet_dev_rerun
python run_dark_local.py --cache v4_cache.zip --images DATA_ROOT --bank SHEET_METAL_BANK --category sheet_metal --split check --roi 24 0 232 256 --out sheet_check_rerun
python run_dark_local.py --cache v4_cache.zip --images DATA_ROOT --bank VIAL_BANK --category vial --split check --roi 88 48 169 241 --out vial_transfer_rerun
```

本地实跑通过 `sheet_cpu_full.py` 使用同版 Anomalib 的 PatchCore 评分方法和缓存的骨干权重。各组的输出与配置位于 `results/`，主表为 `main_results.csv`，`dark_local_detection_and_localization.png` 可用于汇报。`sheet_check_bad000_case_maps.npz` 保留了示例案的数值热图、候选框和掩膜。Vial 与 sheet_metal 两组都是已观察过的公开数据，结论是条件固定后的探索性复核。光照专家实验沿用独立口径，本次未重跑。
