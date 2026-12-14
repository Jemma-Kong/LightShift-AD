# 来源与许可记录
- 基线脚本与Notebook：成员三2026-12-03交付，保留快照；直接调用Anomalib的PatchcoreModel及torchvision预训练骨干，未复制其库源码。
- Anomalib 2.2.0：https://github.com/open-edge-platform/anomalib/tree/v2.2.0 。安装包许可与第三方依赖各自适用。
- torchvision Wide ResNet-50-2 ImageNet1K V1：运行时下载预训练权重，不在仓库分发。
- PatchCore论文/作者参考：https://github.com/amazon-science/patchcore-inspection 。本仓库当前基线使用Anomalib实现，不声称与作者实现完全相同。
- MVTec AD 2：https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 。不分发数据、案例图或掩码；Kaggle镜像尚未核实逐文件一致性。
- reports/exploratory为组员提交的轻量配置和预测快照，文件哈希见provenance.json。
项目代码许可证尚未确定；本记录不替代各组件、数据或权重的许可。


## Motor监督探索交接（2026-12-05）
- 原图与官方标签来自[ChengYuQi99/M2AD](https://huggingface.co/datasets/ChengYuQi99/M2AD)，revision`05abc5d03167354a7ef98541236b5c0bd00abadf`；上游dataset card标注Apache-2.0。完整数据在Release交接包，不进入Git历史。
- ResNet18/Wide ResNet50-2为torchvision官方ImageNet1K权重；原权重来源、SHA256、PyTorch/torchvision许可证副本随交接保存，不将项目未确定的许可证套用到这些资产。
- CAE+K-means、VAE+GMM、IDEC为本次任务实现；方法原论文链接与改动范围见experiments/motor_unsup_20261205/method_sources.json，不冒称官方代码复现。
- 新监督实验不是官方M2AD normal-only benchmark协议，使用缺陷训练标签并重划分，所有历史曝光和比较限制均已披露。
