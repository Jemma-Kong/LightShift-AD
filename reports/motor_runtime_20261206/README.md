# Motor端到端测速固定结果

三折各A/B三次，18个runs目录。每次200输入，B实际选择40张并运行定位。A平均28.962ms/图、B39.294ms/图；峰值allocated66.236/241.935MiB。600唯一开发图A FP3/FN14、B FP3/FN4，所有最终报警与参考一致。

均摊不是在线响应：B先等全批初检后排序。analysis提供逐次与逐折统计、所有数值偏差和稳定性；job_status记录原始命令。重复推理不是新的独立样本。

[完整说明与交接包](../../docs/handoffs/motor_runtime_20261206/README.md)
