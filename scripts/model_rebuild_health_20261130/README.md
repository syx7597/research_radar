# 重建任务独立健康观察器

该观察器与已冻结的 `scripts/model_rebuild_20261130/`、`plan.json` 独立，不改变训练调度。每 30 秒通过已有 SSH 连接读取控制器及登记作业；以**本地单调时钟**计算控制器心跳连续不变的时间，180 秒后记录 `attention_required`。两台机器的墙上时钟不参与超时比较。连接连续不可读 180 秒也明确记录需接管。

控制器正常报告五个模型完成时退出；如已有异常副本正在复制，先等待这次有超时限制的复制结束。控制器异常、等待人工恢复或心跳停滞时继续观察，直到正常完成或观察器自身时间上限（默认 8 小时）。观察器不会重启训练、发信号、写远端文件、修改控制器状态或发送正常备份 ACK。

## 启动与查看

从项目根目录运行，复用现有 SSH master 和已核对的 known-hosts 文件。参数中的连接信息由当前操作者填写，不保存密码。

```bash
python3 -u scripts/model_rebuild_health_20261130/observe.py \
  --plan results/agent_feedback/rebuild_20261130_v1/plan.json \
  --host yxsong@SERVER \
  --control-path /absolute/path/to/ssh-master \
  --known-hosts /absolute/path/to/verified-known-hosts \
  --max-hours 8
```

默认前台运行；需要后台执行时由操作者按现有进程管理方式启动。本目录交付时未访问 SSH、未启动观察器。

本地结果位于 `results/agent_feedback/rebuild_20261130_v1/health_observer/`：

- `status.json`：最新观察、异常原因、登记作业状态和异常备份列表。
- `events.jsonl`：状态变化记录。
- `last_remote_snapshot.json`：最近成功读取的原始控制器和作业快照。
- `recovery_backups/<模型>/<清单哈希>/`：异常接管副本，与正常适配器备份分开保存。

退出码 0 表示读取到控制器及五个模型的正常完成状态；退出码 2 表示观察器时间上限到达，需要人工接管。异常训练、连接失败和备份错误在观察期间明确写入本地状态。

## 异常备份校验

发生异常后，仅处理本计划中已登记且 `completed`、返回码 0、有结束时间的作业。远端只读核对账号、计划 SHA、作业命令、模型输出目录、训练结果、输入计数和数据身份；读取 `model/`、`input_manifest.json` 和 `run_result.json` 的文件大小及 SHA-256。复制前后再次计算远端清单，逐文件核对本地大小及 SHA，然后把临时目录移为不可覆盖的清单哈希目录。异常备份在独立单线程工作器中串行完成，观察线程继续读取心跳；超时时间同时受观察器剩余总时间约束。

已有同一清单副本会重新校验并复用；错误副本保留并报告，不覆盖为成功。路径穿越、符号链接、身份不符及复制过程中变化的文件会被拒绝。`exception_backup_verification.json` 明确标记异常接管副本及 `normal_controller_ack_sent: false`；它不能替代原控制器的正常备份确认，后续由操作者核对处理。

```bash
python3 scripts/model_rebuild_health_20261130/test_observe.py
```

上述测试全部使用本地临时目录与远端接口替身，不连接服务器。
