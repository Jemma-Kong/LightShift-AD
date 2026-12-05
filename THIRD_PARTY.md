# 来源与许可记录
- 基线脚本与Notebook：成员三2026-12-03交付，保留快照；直接调用Anomalib的PatchcoreModel及torchvision预训练骨干，未复制其库源码。
- Anomalib 2.2.0：https://github.com/open-edge-platform/anomalib/tree/v2.2.0 。安装包许可与第三方依赖各自适用。
- torchvision Wide ResNet-50-2 ImageNet1K V1：运行时下载预训练权重，不在仓库分发。
- PatchCore论文/作者参考：https://github.com/amazon-science/patchcore-inspection 。本仓库当前基线使用Anomalib实现，不声称与作者实现完全相同。
- MVTec AD 2：https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2 。不分发数据、案例图或掩码；Kaggle镜像尚未核实逐文件一致性。
- reports/exploratory为组员提交的轻量配置和预测快照，文件哈希见provenance.json。
项目代码许可证尚未确定；本记录不替代各组件、数据或权重的许可。

## Motor困难负样本对照（2026-12-06）
- 本轮compare_roi.py与清单来自成员一GPU困难负样本工作包，接收归档SHA及实际执行脚本SHA均记录。上轮detector源提交23da918，三个基础模型引用已发布定位Release的固定SHA。
- 使用torchvision ResNet18/FPN/Faster R-CNN及官方ImageNet初始化，不复制其库实现；本轮仅训练最后RoI分类层。Motor来自[固定M2AD revision](https://huggingface.co/datasets/ChengYuQi99/M2AD/tree/05abc5d03167354a7ef98541236b5c0bd00abadf)，原图不进入Git；样例红框为GT，绿框为实际冻结阈值后的预测。各自来源条件适用，项目许可证仍未确定。
