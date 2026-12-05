# 端到端测速执行源码

输入任务源于37b776d；run_crops.py是收到的原版。benchmark_worker.py和runtime_models.py是实际现场像素推理入口，run_benchmarks.py按三折每路径三次、A/B交替的新进程执行。timed worker只读路径和模型配置，禁止读取冻结GT/参考分数与框。

preflight.py依赖既有完整Motor环境和前轮模型；归档使用runtime_20261206布局，GitHub实验目录不等于已配置运行环境。公开configs为去路径的执行记录，复跑须在新目录另冻本地配置，保留原18次证据。head权重及完整日志在Release；不覆盖或拿试跑代替正式测量。

[方法、口径、模型来源与Release](../../docs/handoffs/motor_runtime_20261206/README.md) · [原始记录](../../reports/motor_runtime_20261206/)
