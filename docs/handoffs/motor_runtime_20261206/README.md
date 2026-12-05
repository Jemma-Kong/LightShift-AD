# Motor端到端GPU测速：224初检与20%局部复查

按成员一输入提交`37b776d`完成真实测速入口，三折、A/B各3次，共18次正式测量。**28.96/39.29ms是200图整批均摊，不能当作单张在线最终响应。**

| 路径 | 200图平均秒 | 均摊ms/图 | 吞吐图/秒 | 峰值allocated MiB | FP/300正常 | FN/300缺陷 |
|---|---:|---:|---:|---:|---:|---:|
| A：仅224初检 | 5.792 | 28.962 | 34.528 | 66.236 | 3 | 14 |
| B：初检＋20%局部复查 | 7.859 | 39.294 | 25.449 | 241.935 | 3 | 4 |

B耗时为A的约1.357倍，均摊增加10.33ms/图、约35.7%。同600张已有开发图最终报警与参考逐张一致；这不是新盲测或新的独立精度提升证据。

## 真实执行的路径

- A实际读取原始PNG、解码、224预处理、运行冻结分类器，保留layer3后的FP16边界和原模型阈值。
- B重新运行相同初检；只在放行图中按真实GPU分数和原图中央灰度计算0.75分数秩＋0.25暗度秩，批内选40张。每批都现场运行40次原448检测器，使用其第一候选框，按pair的low几何从224整图裁为96，再真实运行冻结ImageNet特征网和重建线性头；无候选沿用初检。
- 600个唯一输入共120次定位复查，其中72次实际有框并调用low裁块编码器；其余仍消耗定位器时间。高分辨率original裁块分支没有进入计时路径。参考CSV/GT只在测后验收，worker不读取它们，也没有使用预存框代替定位。

## 计时口径

同机batch1，每折A1/B1/B2/A2/A3/B3交替；每次独立进程，仅加载该路径模型。先运行同路径一个完整200图预热批次，再CUDA同步并墙钟测一个完整批次。OS文件缓存未清空；没有解码图像缓存。A每批打开/解码200 PNG，B为200＋40，复查中一份RGB共享给定位和crop。

计时含PNG读/解码、预处理、传输、真实网络、分数回CPU、灰度、排序和复查，至内存中最终报警生成；模型加载、CUDA初始化、预热、头重建、写报告另列。峰值为本进程torch allocated，含驻留模型，不是整卡显存；reserved也保留。机器RTX5070 Laptop8GB，torch2.11.0+cu130。独立CPU复查头重建89.521秒，未计入GPU推理。

B需等全批200图初检后才知道哪些图要复查；per_image.csv单列队列等待、排序及最终判定时刻。计算P95和均摊ms不能解释为在线单图延迟；整批P95还假定200图起始同时可用。

## 分数和路由偏差如实保留

batch1初检相对旧16前缀/32分类头批次的最大概率差约0.029354；CPU重建head的low概率相对参考最大差约0.006885，GPU相对重建CPU low最大差约0.003680。初检与最终报警均未改变。

首折两张正常图交换复查资格（两图×三次重复＝6条差异记录），另外两折名单完全一致。所有重复内部的报警与路由稳定。选中图第一候选框几何全部精确匹配参考。

离线两个最大首折分差样本在恢复16/32计算批次后精确复现参考；正式不补批，始终batch1。另把同一批实测灰度固定、只离线恢复参考初检分数时，复查名单恢复一致；该诊断不参与测速或实际选图。

## 精确入口

1. `analysis/overall_timing_and_accuracy.csv`、`per_fold_timing_summary.csv`、`all_timing_repeats.csv`：整体、逐折及18次原始时长/显存/分量。
2. `runs/foldN_A|B_repeatK/timing.json`、`per_image.csv`、`predictions.json`：每次原始记录。
3. `analysis/reference_deviations_all.csv`、`reference_alarm_or_route_changes.csv`、`repeat_stability.csv`：全部偏差和稳定性。
4. `analysis/paired_decisions_600.csv`、`final_audit.json`：唯一600图配对与执行验收。
5. `crop_rebuild_timed/`：实际使用的三个head、内验证阈值及CPU输出；`crop_rebuild_timing.json`为重建计时。
6. `execution_code_frozen.json`、`protocol_frozen.json`、`job_status.json`：执行代码、配置和完整命令/退出码。

## 复现与交接

GitHub源码在experiments/motor_runtime_20261206，结果在reports/motor_runtime_20261206；归档执行布局为runtime_20261206。使用既有完整Motor研究环境、前轮224三折完整模型、原448三个detector和官方ImageNet权重。路径与模型SHA在配置/协议中，不可跨折混用；公开路径以占位符替换，异地复跑应保留原证据，在新目录另冻本地配置。

前轮模型下载：[224/448模型](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-resolution-224-448-20261205) · [定位模型](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-localization-448-20261206)。本包不重复提供大模型/原图，实际重建npz头随Release提供。所有正式测量只用low；收到的run_crops.py按设计用fit两尺度训练同一head。

试跑、输入布局核对、一个辅助探针编码读取错误及修复记录均保留，不混入18次正式统计。原权重、头、阈值、PNG和计时代码SHA检查通过；排序另行复算。已有开发图多轮曝光，不将重现FP3/FN4说成独立验证。此前私有跨数据集研究没有发布。

公开副本只去个人路径、更新显示的发布状态，原始本地文件不变；SHA映射见publication_provenance.json。原协议local-only字段为GPU执行阶段历史状态，本次另获授权。数据/权重各自上游条件适用。

[完整报告、源代码、18次记录和重建头下载](https://github.com/Jemma-Kong/LightShift-AD/releases/tag/motor-runtime-20261206)


[实际计时源码](../../../experiments/motor_runtime_20261206/) · [18次原始结果](../../../reports/motor_runtime_20261206/)
