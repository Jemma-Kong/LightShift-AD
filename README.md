# LightShift-AD

**Studying industrial visual anomaly detection under illumination shifts.**

研究问题：在正常样本训练条件下，如何降低光照变化引起的误报，同时保留真实缺陷的检测与定位能力？

> 当前阶段：文献调研、数据检查与基线准备。尚未确定改进算法，没有可报告的模型性能。这里的示例仅用于检查工具，不是实验数据。

## 快速开始

基础工具只需要 Python 3.10+，不需要 GPU 或第三方库。在仓库根目录运行：

```bash
python scripts/validate_manifest.py examples/manifest.csv
python -m unittest discover -s tests -v
```

第一条命令检查数据清单的字段、标签、分区及场景隔离；示例路径是占位符，不检查文件存在。真实清单使用：

```bash
python scripts/validate_manifest.py path/to/manifest.csv --root path/to/dataset --check-files
```

这里只验证数据清单，不检查图像内容或计算模型指标。PatchCore训练与评价入口将在成员二、三验证参考实现后接入；当前不提供占位训练命令。

## 研究路线

1. 核对 MVTec AD 2 的官方数据与评价协议，固定开发和最终评价范围。
2. 复现 PatchCore，记录光照条件下的误报、漏检和资源成本。
3. 结合论文和实际现象提出假设，先比较简单方案，再验证核心改进。
4. 根据开发验证结果持续迭代算法与建模，完成公平对照和消融。
5. 冻结配置后完成最终评价，公开结论、局限和复现说明。

## 文档导航

- [协作与代码交接](CONTRIBUTING.md)
- [数据清单协议](docs/data_protocol.md)
- [实验与评价协议](docs/evaluation_protocol.md)
- [任务与阶段交付](docs/roadmap.md)
- [文献记录模板](docs/literature_template.md)
- [算法迭代模板](docs/iteration_template.md)
- [实验记录示例](configs/experiment.example.json)
- [第三方来源与许可状态](THIRD_PARTY.md)

## 目录

```text
configs/       实验记录配置示例
examples/      人工构造的工具示例
scripts/       不依赖训练框架的基础检查工具
tests/         数据协议关键行为检查
docs/          协议、文献、迭代与进度
.github/       持续检查与协作模板
```

## 数据与结果

主数据集：[MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)。数据需按官方许可获取，不随仓库分发。

基线参考：[PatchCore作者代码](https://github.com/amazon-science/patchcore-inspection)。当前尚未引入其实现或权重。

结果状态：**尚无正式实验结果**。后续结果需附配置、代码版本、划分、重复次数和原始记录位置，不用示例或预期数值填充成绩表。

## 项目状态与许可

这是进行中的课程研究项目。许可证尚未选定，不能将本仓库视为已授予开源复用许可；引入第三方组件后需保留相应声明。代码、数据和权重的许可分别核对。
