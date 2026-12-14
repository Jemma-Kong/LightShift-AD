# Ring A000 木环分割网络对照

2026 年 12 月 14 日 · 成员一 GPU 交接

[下载结果包（250 KB）](https://github.com/Jemma-Kong/LightShift-AD/releases/download/ring-seg-results-20261214/ring_results.zip) · [查看全部附件](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/ring-seg-results-20261214) · [实测汇总](summary.csv) · [逐件配对差异](paired_by_object.csv)

结果包包括原始训练日志、源码、配置、逐件预测、配对比较、测速与权重摘要。复查权重和热图时，下载对应折的附件。每折约 757 MB，包含 12 个从零训练的模型和 160 张折内种子平均热图。

[第 0 折](https://github.com/Jemma-Kong/LightShift-AD/releases/download/ring-seg-results-20261214/f0_weights_maps.zip) · [第 1 折](https://github.com/Jemma-Kong/LightShift-AD/releases/download/ring-seg-results-20261214/f1_weights_maps.zip) · [第 2 折](https://github.com/Jemma-Kong/LightShift-AD/releases/download/ring-seg-results-20261214/f2_weights_maps.zip) · [四个压缩包的校验值](SHA256SUMS.txt)

## 哪些结果值得汇报

**同结构 U-Net 使用十灯后，验证组的平均像素 AP 提高 9.48 个百分点，报警且定位正确的实物增加 2 件。** 按 9 件可见缺陷逐件配对，6 件 AP 上升，3 件下降。10,000 次实物配对重采样给出的 95% 描述性区间为 +2.76 至 +16.99 个百分点。开发组的相同对照提高 23.05 个百分点，正确报警且定位的件数由 19 增至 24。

**十灯轻量网络在验证组平均像素 AP 最高，单模型前向最快。** 相对十灯 U-Net，AP 高 2.89 个百分点，逐件 5 胜 4 负，描述性区间为 −0.06 至 +6.25 个百分点，覆盖零。两者均报警且定位 8 件，十灯 U-Net 多匹配 1 处区域。轻量网络相对十灯 DeepLabV3+ 的 AP 高 6.36 个百分点，区间为 +2.26 至 +11.62 个百分点。结论限于本次从零训练、固定 300 步的实现。

### 另列验证组的 20 件实物

以下按 A000 视角标签，11 件正常、9 件可见缺陷，共 16 处标注。平均像素 AP 只在有可见缺陷的实物上计算，包含漏检件。定位件数要求报警且至少一框匹配，区域匹配数按前三框计，IoU 至少 0.5。

| 模型 | 平均像素 AP | 误报 | 漏检 | 报警且定位 | 匹配区域 | 单模型前向中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 轻量十灯 ours10 | 73.48% | 0/11 | 1/9 | 8/9 | 10/16 | 17.88 ms |
| 单灯 U-Net | 61.12% | 3/11 | 1/9 | 6/9 | 10/16 | 66.27 ms |
| 十灯 U-Net | 70.59% | 2/11 | 1/9 | 8/9 | 11/16 | 66.64 ms |
| 十灯 DeepLabV3+ | 67.12% | 3/11 | 1/9 | 8/9 | 11/16 | 316.66 ms |

### 开发组三折留出的 60 件实物

每件在其留出折统计一次。共 31 件正常、29 件可见缺陷、51 处标注。此表与验证组不合并。

| 模型 | 平均像素 AP | 误报 | 漏检 | 报警且定位 | 匹配区域 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 轻量十灯 ours10 | 75.53% | 9/31 | 2/29 | 21/29 | 35/51 |
| 单灯 U-Net | 50.03% | 8/31 | 7/29 | 19/29 | 28/51 |
| 十灯 U-Net | 73.08% | 6/31 | 2/29 | 24/29 | 39/51 |
| 十灯 DeepLabV3+ | 62.84% | 7/31 | 4/29 | 23/29 | 31/51 |

开发组中，十灯 U-Net 比轻量网络少误报 3 件，正确报警且定位多 3 件。两者都漏了 2 件，但只有 `scratch_1_029` 同时漏掉。验证组轻量网络的 0/11 误报不应当作部署保证。

### 三件最有解释力的样本

- `scratch_1_001` 是验证组四个模型共同漏检的实物。每组均为 0/3 折报警，没有命中框。掩膜只有 126 个正像素，约占原图 0.012%。面积小是可核实的特征，本轮未验证具体漏检原因。
- `hole_2_scratch_2_024` 和 `scratch_1_025` 在单灯 U-Net、十灯 U-Net 下均有 3/3 折报警。单灯未匹配到框，十灯各匹配 1 处。两件改善发生在定位环节，漏检数保持不变。
- 另有 `scratch_1_002` 在整件标签中异常，当前视角没有缺陷标注。开发组有类似的 `hole_1_033`。整件标签结果在 `summary.csv` 的 `raw_fp`、`raw_fn`，请与视角口径分开。

逐件查阅 `ring_results.zip` 内的 `analysis/<模型>/specimens.csv` 和 `scores.csv`。热图位于各折大包的 `maps/<模型>/f<折号>_<实物编号>.npy`，尺寸为 512×512，保存为 FP16 的平均 logit。验证组报警用三折多数票，定位用三折热图平均后上采样到 1024×1024。

## 运行和验收

- [GitHub 交接源码](https://github.com/Jemma-Kong/LightShift-AD/tree/70c74679886740cfb379acd6971820856e99409c/handoff/member1_gpu/ring_segmentation_20261214) 和 [完整输入包](https://github.com/Jemma-Kong/LightShift-AD/releases/download/ring-seg-gpu-20261214/ring_seg_gpu_full.zip) 对应同一方案。输入包哈希见 `receipt.json`。原始训练、评估、采样和模型代码与指定提交逐字节一致。
- 在 RTX 5070 Laptop GPU 上用原入口 `python -X utf8 -u run.py all` 执行。PyTorch 2.11.0+cu130、FP32、batch 12，四组、三折、每折种子 17/29/43，共训练 36 个模型、10,800 步，保留全部结果。训练从零初始化，无预训练、无早停，未按验证结果调参。每折 32 件拟合、8 件校准、20 件留出，三折各自以 4 件正常校准件的最高分定阈值。
- 程序已检查全部 80 件的缓存、掩膜、800 张原图的清单与九套采样计划。另用本机历史原始 PNG 复核了开发组 600 张图和 29 份非空掩膜，哈希与解码后数组均一致。另 20 件验证组按交接包的缓存和校验值核验。
- 单模型耗时用 batch 1 的常驻张量，每组 120 次，共 480 次 GPU 前向测速。未计读图、特征预处理、多模型集成和后处理。详见 [汇总](summary.csv) 中的 P95、显存和参数量。
- 交接后复检了四包 SHA-256 和 ZIP CRC、36 份权重哈希、480 张热图、2,304 条分折预测和 320 行实物结果。按正常校准件重算阈值及投票，从热图与掩膜独立复算 152 个逐件像素 AP，全部通过。记录见 [verification.json](verification.json)。
- 验证组已用于此前研究，属于内部复核。重采样区间未覆盖重新训练的波动。本次没有访问最终测试集。

## 复查入口

实验编号为 `ring_segmentation_20261214`。本次运行使用 [70c7467 的固定方案](https://github.com/Jemma-Kong/LightShift-AD/blob/70c74679886740cfb379acd6971820856e99409c/handoff/member1_gpu/ring_segmentation_20261214/PROTOCOL.md)，数据出处和处理见 [DATA_NOTICE.md](DATA_NOTICE.md)。[环境与折名单](lock.json)、[预检](gpu_smoke.json) 和 [完成记录](completed.json) 可直接查阅。

逐件结果按模型分为 [轻量十灯](analysis/ours10/specimens.csv)、[单灯 U-Net](analysis/unet1/specimens.csv)、[十灯 U-Net](analysis/unet10/specimens.csv) 和 [十灯 DeepLabV3+](analysis/deeplab10/specimens.csv)。模型目录下的 `scores.csv` 记录各折各个种子及集成的分数和阈值。

使用 Python 3.11 或更高版本，安装 NumPy 和 OpenCV。将四个 ZIP 和 SHA256SUMS.txt 放在同一目录。从本目录运行 `python verify_return.py --folder 下载目录` 核对结果，另加 `--cache 完整输入包解压目录/ring_seg/cache` 可从热图复算像素 AP。直接下载 Release 附件即可获取模型和热图，GitHub 自动生成的源码包没有这些大文件。
