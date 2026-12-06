# Ring 三折 GPU 完整结果与交接

完成输入bb3eb14要求的后两折独立训练与真实GPU测速，第一折历史冻结；迁移的是Motor的20%复查流程，使用Ring自己的训练实物。

|折|正常/缺陷|初检FP/FN|漏检入选/总漏检|救回图/涉及实物|新增误报|复查FP/FN|A/B均摊ms每图|
|---|---:|---:|---:|---:|---:|---:|---:|
|fold0|100/100|49/10|2/10|0/0|1|50/10|95.35/142.81|
|fold1|100/100|38/32|15/32|4/4|1|39/28|29.30/39.53|
|fold2|110/90|41/28|14/28|3/1|1|42/25|33.37/44.77|

实际图片标签正常310/缺陷290，共600张、60实物。第三折为110/90；hole_1_033的10张图官方image_anomaly=0，按正常计数。三折各自阈值/模型，重复测速不能当作新增独立样本。

## 精确入口

```text
experiments/ring_remaining_gpu_20261207/      # 收到的后两折代码、划分和便携复跑入口
reports/ring_threefold_20261207/              # 三折独立分析、两新折原始initial/local/timing及审计
docs/handoffs/ring_threefold_20261207/        # 本文、完整报告和公开副本SHA映射
Release ring-threefold-results-20261207     # 两新折模型/代码/全部日志/案例、历史fold0轻量参考
```

先读[完整报告](REPORT.md)与reports中的analysis/threefold_summary.csv、paired_600.csv、by_object.csv、selected_miss_crop_diagnostics.csv。报告逐折回答选图覆盖、条件救回、误报代价和计算成本；GPU批量参考与实际batch1重算差异分别保留。

原代码/划分/原图不变，无新增亮度增强，两个新折独立从ImageNet初始化，32fit/8val/20held实物，梯度/裁块仅fit、初检选型与阈值仅val、复核阈值仅val正常。冻结骨干eval/no_grad批量提取全部图是固定特征计算，held不参与拟合；动态索引守卫、反事实标签不影响选图检查及模型/输入SHA验证随包。原代码保留收到的CRCRLF字节。

每路径各三次真实GPU新进程，预热一整批后同步墙钟测200图；PNG重新解码，B现场40次定位并实际执行有候选的裁块。worker不读GT/参考分数，read_guard记录保留。模型加载/初始化/预热单列，OS缓存不清空；**ms每图是200图批次摊销，不是在线单图最终响应**，B需等待整批初检排序。allocated/reserved为本进程PyTorch统计。

三折全部为已有项目观察历史的开发图。fold0初检历史来自CPU，本轮fold1/2为GPU；第一折不重训、不变权重。官方ImageNet预训练来源已声明，不能宣称绝对无预训练来源重合。事后GT裁块覆盖/重采样估计仅作诊断，未反馈训练或阈值，不把它当“模型一定能看清”的证明。

## 下载与独立复跑

[Release完整包与阅读包](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/ring-threefold-results-20261207)：完整包包含两个新折的head、detector、crop_head、完整classifier及一份shared ImageNet权重、全部源码/逐图预测/18次计时（包含历史fold0）、训练/读取审计/日志与案例。阅读包省略模型和案例图，完整数值结果保留。第一折大模型继续引用[原Release](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/ring-fold0-results-20261206)，原600图/29掩膜使用[既有输入目录](https://github.com/Jemma-Kong/LightShift-AD/tree/main/handoff/member1_gpu)。

完整包解压后，`python reproduce_ring_remaining.py --input-zip 原908MB输入ZIP --out 全新目录`，脚本验证两ZIP的SHA256/CRC并运行原始run_remaining.py。旧结果配置已去机器路径，不可直接运行旧config；新目录生成本机配置。只补齐归档模型的输入链接可在run目录执行原run_remaining.py --prepare-only，实际重测需新目录防止原脚本复用已有timing。

公开整理只去本机路径、转码旧编码日志和补充发布说明，二进制模型与预测数值不变，原本地归档保持。每包SHA256SUMS.json为当前变体清单；original_handoff_SHA256SUMS.json及模型核验哈希为原本地快照，映射在publication_provenance.json。旧日志/协议的local-only字段保留历史状态；本轮用户已明确授权上传。

仅发布本轮Ring结果和已公开第一折参考，旧私有跨数据集/消融研究不包含。数据、案例、掩膜、ImageNet与第三方组件各自上游条件适用，项目许可证仍未确定。


[基于三折证据的限制分解与下一轮依据](ASSESSMENT.md)：39张漏检未入选，15张入选窗口未覆盖GT；1张图级救回也未覆盖GT，不把图级TP当作定位命中。
