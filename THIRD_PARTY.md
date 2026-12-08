# 来源与许可记录
- 基线脚本与Notebook：成员三2026-12-03交付，保留快照；直接调用Anomalib的PatchcoreModel及torchvision预训练骨干，未复制其库源码。
- Anomalib 2.2.0：https://github.com/open-edge-platform/anomalib/tree/v2.2.0 。安装包许可与第三方依赖各自适用。
- torchvision Wide ResNet-50-2 ImageNet1K V1：运行时下载预训练权重，不在仓库分发。
- PatchCore论文/作者参考：https://github.com/amazon-science/patchcore-inspection 。本仓库当前基线使用Anomalib实现，不声称与作者实现完全相同。
- MVTec AD 2：https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 。不分发数据、案例图或掩码；Kaggle镜像尚未核实逐文件一致性。
- reports/exploratory为组员提交的轻量配置和预测快照，文件哈希见provenance.json。
项目代码许可证尚未确定；本记录不替代各组件、数据或权重的许可。

## Motor随机专家机制对照（2026-12-08）
- GPU输入包来自f3011c5，原Motor固定特征/统一head/CAE历史沿用已公开研究环境，未使用Ring权重。
- M2AD Motor原图/掩膜不入Git，Release提供同源固定特征缓存及所需ImageNet/global/专家权重，各自原条件适用。此为已观察200图的开发对照，随机路径表不等于部署路由器。
