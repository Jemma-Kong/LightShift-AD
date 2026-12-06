# 来源与许可记录
- 基线脚本与Notebook：成员三2026-12-03交付，保留快照；直接调用Anomalib的PatchcoreModel及torchvision预训练骨干，未复制其库源码。
- Anomalib 2.2.0：https://github.com/open-edge-platform/anomalib/tree/v2.2.0 。安装包许可与第三方依赖各自适用。
- torchvision Wide ResNet-50-2 ImageNet1K V1：运行时下载预训练权重，不在仓库分发。
- PatchCore论文/作者参考：https://github.com/amazon-science/patchcore-inspection 。本仓库当前基线使用Anomalib实现，不声称与作者实现完全相同。
- MVTec AD 2：https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 。不分发数据、案例图或掩码；Kaggle镜像尚未核实逐文件一致性。
- reports/exploratory为组员提交的轻量配置和预测快照，文件哈希见provenance.json。
项目代码许可证尚未确定；本记录不替代各组件、数据或权重的许可。

## Ring第一折GPU复查（2026-12-06）
- 输入代码/划分/CPU初检来自1936e74，完整输入LFS包来自341b7c8。M2AD Ring数据不等同于上述MVTec AD2。
- torchvision ResNet18/FasterRCNN、官方ImageNet初始化及M2AD数据各自条件适用，600原图/29掩膜不进入Git；Release仅含14张描述性案例，使用仍遵循原数据许可。
- 新的Ring局部模型及真实GPU流水线结果如实公开，负结果保留；不是新盲测或零样本Motor权重迁移。项目代码许可证仍未确定。
