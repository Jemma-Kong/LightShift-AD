# LightShift-AD

Studying illumination-robust industrial anomaly detection with fixed memory budgets.

研究问题：如何减少光照引起的正常样本分数漂移，同时保留小缺陷检测能力？

**状态（2026-12-04）：三类首轮探索基线已有逐图结果；图像指标独立复算通过。核心改进已形成待验证方案，尚未实现验证，不宣称优于PatchCore。**

## 从哪里开始
1. [研究主线、公式、实验矩阵与五人分工](docs/research_decision_2026-12-04.md)
2. [首轮结果与限制](reports/exploratory/README.md)
3. [Kaggle Notebook](notebooks/lightshift_baseline.ipynb) · [基线运行说明](baselines/patchcore/README.md)
4. [成员二交接](docs/handoffs/member2_2026-12-04.md) · [成员三交接](docs/handoffs/member3_2026-12-04.md)
5. [审查发现](docs/review_findings_2026-12-04.md)

## 当前主线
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


## 2026-12-05 Motor分辨率开发对照

[224/448三折完整交接](docs/handoffs/motor_resolution_20261205/README.md)：同600张原训练图的折外配对结果，224 FP3/FN14，448 FP2/FN19。448找回6张、新漏11张，不宣称分辨率提高必然带来改进。六份预测、实际代码、实物隔离审计与[模型Release](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-resolution-224-448-20261205)均提供；原验证/测试未参与本轮，不能与原测试95%直接比较。
