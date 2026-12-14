# 数据和实现来源

本交接包使用 Cao、Cheng 等人的 [M²AD 数据集](https://huggingface.co/datasets/ChengYuQi99/M2AD/tree/05abc5d03167354a7ef98541236b5c0bd00abadf)。固定版本 05abc5d03167354a7ef98541236b5c0bd00abadf 的数据卡标明 Apache-2.0。[数据集论文](https://arxiv.org/abs/2505.10996) · [项目主页](https://hustcyq.github.io/M2AD/) · [随包数据许可](DATA_LICENSE.txt)。

本组将原 1024×1024 PNG 用 OpenCV 灰度解码，以 INTER_AREA 缩小为 512×512，按灯号 I01–I10 排列。掩膜按灰度 ≥128 二值化并保留 1024 分辨率。本视角无标注的实物用全零掩膜。只分发 Ring A000 的 60 件开发和 20 件验证的处理后数组，不含原始测试图、测试名单和测试标签。meta/png_sha256.json 列出 800 张原图和 38 份非空掩膜的原始 SHA-256。meta/items.json 给出处理后像素校验值和来源路径。

分折来自成员三交付，旧网络及历史权重来自本组 12 月 12 日研究。当前代码独立实现了适配本任务的 [U-Net](https://arxiv.org/abs/1505.04597) 和 [DeepLabV3+](https://arxiv.org/abs/1802.02611)。后者调用 torchvision 的 ResNet-50，不使用外部预训练权重。各软件包适用各自的许可证。DATA_LICENSE.txt 仅用于本包中的 M²AD 衍生数据。
