# LightShift-AD

[成员一 GPU：Ring 完整交接包（数据、权重、后两折代码）](handoff/member1_gpu/README.md)

同一个零件换一种光照，缺陷还看得出来吗？LightShift-AD 研究工业质检中的误报和漏检，并记录减少漏检需要付出的计算成本。

## 当前进展 · 2026-12-06

| 研究问题 | 已有观察 | 实验记录 |
| --- | --- | --- |
| 按光照分组后分别训练专家，有没有帮助？ | Motor 首轮 200 张内部评估图上，统一监督模型误报 5 张、漏检 5 张，分组专家误报 6 张、漏检 7 张。针对暗图单独做清晰度增强仍待独立对照。 | [监督基线与专家](https://github.com/Jemma-Kong/LightShift-AD/tree/1107a64b118e3f44ee5fcd908d16031ad718a1a6/reports/exploratory/motor_supervised_20261205) |
| 单独使用局部检测器，能找到孔洞吗？ | 39 张可辨识孔洞图中，10 张的报警框与标注框 IoU 达到 0.5。整图报警和正确定位分别统计。 | [定位实验](https://github.com/Jemma-Kong/LightShift-AD/tree/e64a8070116291d5572165827520b93f358f3d78/reports/motor_localization_20261206/analysis) |
| 选择困难负样本微调有帮助吗？ | 随机区域微调和困难区域微调命中了相同的 10 张孔洞图。 | [配对结果](https://github.com/Jemma-Kong/LightShift-AD/tree/b8b1d4e9ee726a23bd602b53a7e2d6ce4e750ee4/reports/motor_hard_negative_20261206/analysis) |
| 只给部分图追加局部复查，代价多大？ | Motor 同一批 600 张开发图上，复查 20% 后，误报维持 3 张，漏检从 14 张降至 4 张。含 PNG 读取的整批平均耗时从 28.96 增至 39.29 毫秒/张。复查需要先完成整批排序。 | [端到端测速](https://github.com/Jemma-Kong/LightShift-AD/tree/bd8db2cc78ee417e35122a8abef52471baaf93a2/reports/motor_runtime_20261206/analysis) |

Motor 的结果来自内部开发实验。同一实物有多张光照图，600 张图不能视作 600 个独立零件。优先验证的问题是，暗图增强能否额外找回缺陷，以及局部复查的收益能否延续到其他零件。

## 成员提交入口

[成员二文献总表与优先阅读任务](docs/member2_literature/README.md)

[成员四实验总报告与 PPT 资料入口](reports/member4_report_kit/README.md)

- [成员三的基线与缓存交付](https://github.com/Jemma-Kong/LightShift-AD/tree/f3dac9fbfbaec8382ce8a15ecdba3c3ba720263e/)
- [成员四的实验报告](https://github.com/Jemma-Kong/LightShift-AD/tree/8a2881e5e1f66c12e92cb6f9de5c3d7e55dc8420/reports/member_4)
- [Motor 输入分辨率对照](https://github.com/Jemma-Kong/LightShift-AD/tree/8b1b0ac515b0c02d85295ded48a1250ca9bbcc00/reports/motor_resolution_20261205)

## 首轮 PatchCore 基线与复现
1. [研究主线、公式、实验矩阵与五人分工](docs/research_decision_2026-12-04.md)
2. [首轮结果与限制](reports/exploratory/README.md)
3. [Kaggle Notebook](notebooks/lightshift_baseline.ipynb) · [基线运行说明](baselines/patchcore/README.md)
4. [成员二交接](docs/handoffs/member2_2026-12-04.md) · [成员三交接](docs/handoffs/member3_2026-12-04.md)
5. [审查发现](docs/review_findings_2026-12-04.md)

## 12 月 4 日的 PatchCore 实验设计
固定总特征库预算，分别保留原始正常特征和光照增强特征，比较普通合并库与受控分数修正。聚合策略独立消融，实验支持后再组合。先修复基线和接口，再持续根据失败案例改进算法。

## 可运行内容
Kaggle基线依赖GPU环境和MVTec AD 2挂载；入口见上方说明。Notebook是成员三提交快照，维护者尚未端到端GPU复跑。
基础校验无需深度学习环境：
```bash
python scripts/validate_manifest.py examples/manifest.csv
python -m unittest discover -s tests -v
```

## 文档与目录
- `baselines/patchcore/`：首轮代码及依赖；`notebooks/`：Kaggle入口。
- `reports/exploratory/`：轻量原始分数、配置与来源哈希，非最终成绩。
- `docs/`：决策、评价、交接和迭代；`configs/`：配置模板。
- [评价协议](docs/evaluation_protocol.md) · [数据协议](docs/data_protocol.md) · [实验流程](docs/experiment_plan_v2.md)
- [贡献说明](CONTRIBUTING.md) · [来源与许可](THIRD_PARTY.md)

## 数据与结论边界
[MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)数据按官方许可获取，不随仓库分发。Kaggle镜像：`zaidenthiha/mvtec-ad-2-dataset`，尚未逐文件核对官方副本。
can、sheet_metal、vial均已观察结果，作为探索范围。零误报不等于可靠检测；报告同时给出召回、样本量、分光照表现与资源成本。

本项目许可证尚未确定，不默认授予开源复用许可。代码、数据、预训练权重分别遵循各自适用条件。


## 2026-12-05 监督探索对照交接

新增[Motor无监督光照路由与统一监督基线交接](docs/handoffs/motor_supervised_20261205/README.md)，含同划分PatchCore对照、实际代码、冻结结果、初始化/数据隔离审计及Release资产入口。
这是额外使用缺陷训练标签的监督探索分支，**不作为原normal-only主线的无监督改进成绩**；原研究方向和既有协议保持独立。
