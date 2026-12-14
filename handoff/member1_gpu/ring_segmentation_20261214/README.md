# 成员一 GPU · 木环多光照定位对照

要验证两个问题。在同一批木环上，U-Net 看十种光照比只看第一种更容易找对缺陷吗？获得相同十灯信息时，小型联合定位网络与 U-Net、DeepLabV3+ 相比，精度、误报和资源开销各是多少？

[下载完整运行包](https://github.com/Jemma-Kong/LightShift-AD/releases/download/ring-seg-gpu-20261214/ring_seg_gpu_full.zip) · [直接下载 Kaggle Notebook](https://github.com/Jemma-Kong/LightShift-AD/releases/download/ring-seg-gpu-20261214/Ring_Segmentation_GPU.ipynb) · [实验方案](PROTOCOL.md) · [校验值](SHA256SUMS.txt)

## 运行

下载 **ring_seg_gpu_full.zip** 后解压，进入含有 run.py 和 cache 的 ring_seg 目录。已内置 80 件实物的十灯灰度缓存、掩膜、折名单和历史权重。正式对照从零训练，不下载权重。GitHub 自动生成的 Source code 包只提供源码，缺少运行数据。

使用 Python 3.10–3.12 和有 CUDA 支持的配套 PyTorch、torchvision，另需 NumPy 和 OpenCV。建议先用空闲显存 16 GB 以上的 NVIDIA GPU、8 GB 以上可用磁盘。本机仅做了 CPU 核验，实际显存由预检记录。Kaggle 或已有 CUDA 环境只要下面的导入检查通过，无须重装依赖。

```shell
nvidia-smi
python -c "import torch, torchvision, cv2, numpy; print(torch.__version__, torch.cuda.is_available())"
python -X utf8 -u run.py all
```

看到 True 再启动正式实验。一次命令按顺序完成输入校验、四组 GPU 单步自测、36 次训练、逐件评估、同机测速和打包。开始阶段核验约 200 MB 缓存。所有计算可离线完成。每 50 步记一次日志，最后一行以 **COMPLETE** 开头才代表已打包。

Kaggle 用户直接导入上方 Notebook，选择一张 GPU 运行全部单元格。首次下载需要联网。若无法联网，可先将完整 ZIP 作为私有输入挂载到 /kaggle/input，Notebook 会优先查找本地包。结束前先下载输出，临时会话停止后文件可能丢失。

## 交回哪些文件

优先发回 **runs/official/return/ring_results.zip**，其中有中文 REPORT.md、summary.csv、逐件表、成对差异、训练日志、原始测速、协议、运行源码和权重摘要。每项指标以同轮正式输出为准。另保留 f0、f1、f2 三个 weights_maps.zip 和 SHA256SUMS.txt。三个大包各含一折的 12 个模型权重和 160 张折内平均热图，用于复查。

- 开发组三折各留出 20 件，每件只算一次。另 20 件验证组单列，不能合成 80 件测试准确率。
- 单步自测仅用于排错。verified_cpu 里的 73.36% 来自 12 月 12 日旧网络复算。新实验成绩须等 36 个训练任务完成。
- 如果精度没有领先，请照常返回全部结果。禁止看验证分数后换种子、换阈值、挑折或动最终测试集。

## 中断和排错

在同一环境、同一输出路径重跑 all 即可。程序校验已完成权重的 SHA-256 后跳过，未完整保存的单个任务从头重跑。环境变化时另用 --out 指定新目录，避免混入不同硬件或版本。每个目录只允许一个写入进程。

```shell
python -X utf8 run.py check
python -X utf8 run.py smoke --device cpu
python -X utf8 run.py reference
python -X utf8 -u run.py train --fold 0
python -X utf8 -u run.py all
```

以上为可选命令。check 核对全部 9 套取样计划。smoke 只验证单步更新及整图输出。reference 在 CPU 上复算旧网络。train 可按折预跑，完成后接 all。若全套权重已齐，只需重新导出可用 finish。不同模式使用隔离目录。

如缺少 cache 或校验失败，请重新下载 Release 完整包并解压。若显存不足，先结束本人其他 GPU 进程或换大显存机器，保留原始报错与 runs/official/run.log，不要单独缩小某个模型的批量。运行不需要 GitHub 令牌或个人文件路径。

[数据来源与处理](DATA_NOTICE.md) · [实验协议及指标](PROTOCOL.md) · [校验值](SHA256SUMS.txt) · [项目仓库](https://github.com/Jemma-Kong/LightShift-AD)
