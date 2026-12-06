# 成员一 GPU：Ring 后两折完整交接

第一次运行请下载本目录里的两个 ZIP。已经有第一折输入包的同学只需第二个。

1. [下载完整输入、权重和第一折代码（908 MB）](https://media.githubusercontent.com/media/Jemma-Kong/LightShift-AD/main/handoff/member1_gpu/ring_fold0_gpu_handoff.zip)，解压到 ring_input。目录中应直接看到 data 和 weights。
2. [下载后两折脚本和划分（52 KB）](https://raw.githubusercontent.com/Jemma-Kong/LightShift-AD/main/handoff/member1_gpu/ring_folds1_2_gpu.zip)，解压到另一目录，在包含 run_remaining.py 的目录运行下方命令。

```shell
python run_remaining.py --base "../ring_input"
```

脚本依次训练和测量第二、三折。交回各折 initial、local 和 timing 三个结果目录，保留逐图报警和各次计时。
