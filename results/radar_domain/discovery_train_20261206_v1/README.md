# 主动目录读取的共享成功适配

日期：2026-12-06。训练及13项本地备份核验已完成，阶段shared_success_adaptation、模型I_discovery。

以原I_domain为起点，一遍训练576条原训练题的目录读取成功轨迹；原题和完整答案保持。固定学习率5e-5、batch1/accumulation8、原LoRA参数和seed20261003。完成条件为72优化步骤、161923监督token、3191539实际输入token。

运行最多3600 GPU秒，计入领域8小时与项目72小时。原所有费用和未正常收尾的内层预约保留。两端各11项CPU检查、576题执行等价验证及独立AI代码审阅通过。

当前状态见status.json；完成后complete.json记录实际模型哈希与费用。自动备份核对适配器、训练记录、输入清单和运行证据。备份通过后再按原108题评价，当前不会自动启动A/C或重试训练。

见[方案及已完成结果](../../../docs/RADAR_DISCOVERY_ADAPTATION_20261206.md)。

完成记录：72优化步、161923监督token、3191539输入token；外层1219.207848 GPU秒。详见complete.json与local_backup_review.json。问答性能由后续原108题评价确定。
