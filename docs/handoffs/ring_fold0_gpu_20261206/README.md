# Ring 第一折 GPU 结果：20%局部复查未带来收益

使用Ring自己的训练实物拟合局部模型，验证Motor的复查规则能否复用。同200张留出图（正常100、缺陷100，20实物）：**FP49/FN10 → FP50/FN10，找回0张、新增1张正常误报。** 六次真实GPU运行重现相应报警结果。

|路径|正常误报|缺陷漏检|召回|精确率|均摊ms/图 ± SD|吞吐图/s|峰值allocated MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|A：224初检|49/100 (49%)|10/100 (10%)|90%|64.75%|95.354 ± 0.594|10.487|66.236|
|B：初检＋40张局部复查|50/100 (50%)|10/100 (10%)|90%|64.29%|142.809 ± 2.121|7.003|241.935|

B/A墙钟时间约1.498倍。这里是**200图一批的摊销时间**，B需整批初检后排名，不是在线单图最终响应。三次重复是同一200张图，不是600张独立样本。

## 为什么要保留这个负结果

10张漏检都来自scratch_1_026一个实物的10种光照。冻结规则在初检放行图中选40张，只覆盖其中2张，另8张没有进入复查；入选两张的复核分数0.965862001、0.991151543均低于验证正常最高分阈值0.991767675。正常Ring/Good/024/A000_I07.png被新增误报。追加报警结构无法降低初检已有的49%正常误报率。

这轮说明固定规则在此折没有正收益；不根据这200张改阈值或换种子。这是Ring重新训练后的**流程复用**，单折开发验证不能证明跨零件普适性。

## 方法、执行与隔离

- 输入1936e74；完整输入ZIP来自341b7c8分支LFS，SHA256为2ad1680cd20d2097b05ec1500e6078d2c3cc08807e2414ac960761483fe0ac52，649项包内哈希和ZIP CRC通过。Release资产当时starter/404，下载失败、改走LFS和成功记录均保留。
- 实物划分32fit/8val/20held，320/80/200张，每实物10种光照、视角000。训练按image_anomaly为正常170/缺陷150；定位器排除3张不可辨缺陷，使用317张。跨角色实物无重叠，PNG字节及RGB像素无完全重复。
- 复用提供方CPU初检head，224 ResNet18固定至layer3、layer4+FC微调，原阈值0.4166110157966614。检查点fit/val行号与清单一致；历史CPU运行没有被本轮独立重新训练或全程守卫。
- 原始ring_local.py不改：448 FasterRCNN/ResNet18-FPN128，seed42，AdamW lr0.0002、batch2、12轮1908步。BN全eval，fit可辨掩膜灰度>=128、八邻域组件生成框。裁块头为固定ImageNet ResNet18的96px特征＋LogisticRegression(C1)，fit GT框及同光照正常裁块，low/original共同训练，部署仅low。
- 阈值只用40张val正常图最大分，strict >；首次held前记录模型/头哈希与阈值。初检放行图按0.75分数秩＋0.25中央暗度秩选40，第一预测框裁块，最终初检OR复核。
- 实时守卫：梯度/裁块拟合仅fit，掩膜框仅fit，校准仅val正常，held在阈值冻结后只读选中图。原始文件哈希未变；105项冻结参数/BN状态等于原加载参考。旧权重未保存BN计数项导致首版核验报错，按原torchvision构造恢复默认值后通过；两份日志均保留。
- 官方ImageNet迁移学习已声明，未逐张排查其原始训练图。初检留出结果此前已被提供方观察，此为开发结果，不能宣称新盲测或绝对不存在预训练来源重合。

## 测速口径与数值偏差

RTX5070 Laptop8GB，torch2.11.0+cu130，6CPU线程，batch1。A/B各3个新进程，顺序AB/BA/AB；每次完整200图预热，再CUDA同步墙钟测量。OS缓存不清空，但逐次重解码PNG，不缓存解码图像；A每批200次PNG读取，B240次且实际40次定位、40次low裁块编码。

计时含读取解码、预处理/传输、真实网络、分数回CPU、亮度、排名、复查至内存最终报警；模型加载、CUDA初始化、预热和序列化另列。读取守卫开销包含在内。allocated含驻留模型，reserved也报告，不是整卡显存。逐图表保留排队等待、排序、最终可用时刻与P95。六个worker只读200路径/模型配置/PNG/源码，不读GT、掩膜或参考分数。

GPU从原图重新算初检、亮度、选图和复核；相对CPU参考的分数数值差全部保留，六次报警差异0、三个B选图差异0。完整差异见analysis/results.json，不能用参考分数代替真实计时。

## 精确入口

```text
experiments/ring_fold0_gpu_20261206/       # 收到的实际执行源码、划分、复跑入口、旁路守卫
reports/ring_fold0_gpu_20261206/           # 独立复算、200图配对、六次原始预测/计时、审计
docs/handoffs/ring_fold0_gpu_20261206/     # 本文与公开副本SHA映射
Release ring-fold0-results-20261206       # 完整交接含CPU/新模型、14张案例、失败/成功日志
```

优先阅读reports中的analysis/metrics.csv、paired_offline_and_gpu_200.csv、by_object.csv、by_illumination.csv，以及fold0_timing/{A1,B1,B2,A2,A3,B3}/timing.json和predictions.json。fold0_local/paired_200.csv是冻结CPU路由的离线表；两种评估口径分开保留。

## 下载与独立复跑

[完整公开交接包](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/ring-fold0-results-20261206)提供约209MB模型/代码/原始结果/训练与审计日志。阅读包省略二进制模型和原图案例，便于快速定位；两包均含源码、逐图结果与说明。原600图/29掩膜沿用[原始输入ZIP](https://github.com/Jemma-Kong/LightShift-AD/tree/handoff/ring-fold0-complete/handoff)，不重复装入结果包。

完整包解压后：`python reproduce_ring.py --input-zip 原始ZIP路径 --out 新目录`。验证SHA256/CRC后在全新目录跑原run_gpu.py和time_ring.py，环境见audit/pip_freeze.txt。读取守卫脚本与完整命令保存在execution_scripts和audit中；这组工作区审计脚本依赖归档时的目录布局，便携新目录复跑用reproduce_ring.py。

公开副本删除机器路径；异地不得直接使用去路径后的旧config，time_ring.py会为新目录重建。SHA256SUMS.json为公开副本清单，original_handoff_SHA256SUMS.json及audit哈希为原始快照；映射见publication_provenance.json。原始本地包保持不变，local-only字段只记录运行时历史，本次另获发布授权。

M2AD Ring原图、掩膜、案例与预训练权重按各自上游条件使用；项目许可证尚未确定。更早私有跨数据集研究没有纳入。


[GPU实际源码](../../../experiments/ring_fold0_gpu_20261206/) · [结果与审计](../../../reports/ring_fold0_gpu_20261206/)
