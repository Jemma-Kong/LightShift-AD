# 来源与许可记录
- 基线脚本与Notebook：成员三2026-12-03交付，保留快照；直接调用Anomalib的PatchcoreModel及torchvision预训练骨干，未复制其库源码。
- Anomalib 2.2.0：https://github.com/open-edge-platform/anomalib/tree/v2.2.0 。安装包许可与第三方依赖各自适用。
- torchvision Wide ResNet-50-2 ImageNet1K V1：运行时下载预训练权重，不在仓库分发。
- PatchCore论文/作者参考：https://github.com/amazon-science/patchcore-inspection 。本仓库当前基线使用Anomalib实现，不声称与作者实现完全相同。
- MVTec AD 2：https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 。不分发数据、案例图或掩码；Kaggle镜像尚未核实逐文件一致性。
- reports/exploratory为组员提交的轻量配置和预测快照，文件哈希见provenance.json。
项目代码许可证尚未确定；本记录不替代各组件、数据或权重的许可。

## Ring后两折与三折汇总（2026-12-07）
- 收到的代码/划分来源bb3eb14 handoff/member1_gpu，原始52KB脚本ZIP SHA及CRC见输入审计；原始908MB输入复用同SHA。M2AD Ring不是MVTec AD2。
- 新折各自ImageNet初始化、torchvision ResNet18/FasterRCNN；原数据/掩膜不进入Git，Release描述性案例按M2AD原条件使用。历史第一折引用原成果且不改变模型。项目及各组件条件分别适用。
