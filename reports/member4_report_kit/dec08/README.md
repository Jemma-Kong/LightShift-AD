# 12 月 8 日阶段成果与汇报说明

## PPT 主线：多光照工业质检中，局部复检能减少多少漏检？

整图 ResNet18 先看所有照片，再对每批中选出的 20% 做局部复检。Motor 的 600 张开发图上，误报保持 3 张，漏检从 14 降到 4。救回的 10 张来自 2 个实物。整批均摊耗时从 28.96 增至 39.29 毫秒/张，增加约 36%。[Motor 测速与结果](https://github.com/Jemma-Kong/LightShift-AD/pull/6)

Ring 使用自己的训练实物和模型。三折共 600 张，整图初检误报 128、漏检 70。原单框低分辨率复检误报 131、漏检 63。[原三折模型与报告](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/ring-threefold-results-20261207)

| Ring 方法 | 误报照片 | 漏检照片 | 检出的独立缺陷零件 |
|---|---:|---:|---:|
| 单框，缩小图裁块 | 131 | 63 | — |
| 单框，原图裁块 | 136 | 58 | 27/29 |
| 最多三框，原图裁块 | 133 | 57 | 26/29 |

高清裁块多检出的 5 张涉及 3 个实物，均在第二折。原先首框没盖住缺陷的 15 张照片中，检测器增加候选框后有 6 张覆盖到缺陷。最后一行按各折验证集重新校准阈值，反映完整报警结果。按每个坏件至少一张照片报警计算，Ring 单框高清复检多检出一个实物。以上均为开发数据上的探索性对照。

## 材料与复算

- [单框与三框最终逐图结果](ring/final_predictions.csv)、[验证阈值与 CPU 测速](ring/final_calibration.json)、[逐图选框与掩膜覆盖](ring/threefold_candidates.csv)、[分辨率对照](ring/matched_summary.json)。CPU 时间仅覆盖进入复检的图片，与 Motor 的整批 GPU 均摊时间分别报告。
- Ring 脚本沿用实验工作目录布局。复跑时将 ring 目录放在含 data/Ring、weights、models.py、detector_run.py、run_crops.py 及相应 fold0_initial 的原 Ring study 根目录下，将后两折完整交接 ZIP 放入 ring 目录，第一折交接 ZIP 路径作为脚本首个参数。可顺序运行 matched.py、threefold_candidates.py、final_calibration.py。仓库保留了中间结果，可直接审阅。
- [成员五暗图验证](dark_local/main_results.csv)纳入研究报告附录。金属板开发组锐化多检出 2 件，同类检查组及瓶子跨类别检查组均未复现新增检出。局部提亮在金属板两组共救回 9 件，热图峰值命中真实缺陷 0/9。PPT 主讲局部复检。此目录提供逐图证据与代码，完整复跑还需要成员五原包中的 v4 缓存、原图及对应 PatchCore 特征库。
- [光照专家 GPU 工作包](motor_experts/成员一GPU_Motor等量随机专家_1207.zip)用于 Motor 等样本量随机专家对照。现有统一模型误报 5、漏检 5，光照专家误报 6、漏检 7（200 张内部评估图）。三套随机分组已准备，训练结果待回收。解压后按先读说明使用原 Motor 特征缓存及统一模型权重。
