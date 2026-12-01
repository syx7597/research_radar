# 四臂公开复核入口：实现与接续

日期：2026-11-30。状态：`prepared_pending_checkpoints`，`ready: false`。本地控制层与CPU合成测试已完成，真实运行由主代理审阅后决定。本说明中的命令尚未执行，10.5 GPU小时是候选上限，尚未预约。

## 已实现的范围

新增入口为`experiments.agent_feedback.rebuilt_public_runs`，复用原`inference.generate`、`replay_rollout`、`compare_fixed`、`seed_average_bootstrap`和原任务分组定义。旧实现、旧数据、旧结果及重建计划保持原样。

固定比较A1/C1、A2/C2四个续训模型：训练种子20261003、20261004，推理种子统一20261003。开发入口短测取原开发集前8题，每臂完整公开复核取原留出集2,000题。设置保持batch=8、8192上下文、2048总生成token，原执行环境继续使用24次调用、每次192生成token和贪心解码。旧P保留历史参照。

新I的实际权重已由主流程确认与旧I不同。四个新A/C完成后，按实际工件身份冻结新复核。代码允许新旧权重相同或不同，并分别记录`weight_bytes_match_old`；这个字段不触发结果复用、模型选择或跳过检查。

## 冻结前需要到位的材料

1. 五个模型均有完整训练终态、工件清单、本地备份ACK和控制器完成记录。四个续训模型引用同一个新I，语料、训练暴露量、种子与原方案对应。
2. 模型权重/配置、原训练配方、实际训练记录、重建计划与实现、基础模型、知识库、原划分、推理/重放/统计代码和依赖入口完成SHA绑定。实际模型身份由代码读取工件生成，模板中的空字段不用于运行。
3. 服务器普通账号`yxsong`，工程`/home/yxsong/research_radar`，解释器`.venv/bin/python`，Python3.10，`PYTHONHASHSEED=20261003`。代码核对实际解释器、全部安装包版本、核心包导入位置及官方执行器/答案比较器来源。
4. 核对当前跨任务预算账本，填写新的`budget_review.json`。模板中的`outside_ledger_delta_gpu_hours`和`reviewed_at`必须按实际核对结果填写，`status`改为`reviewed`。预算总额保持72 GPU小时，并保留同状态9小时5分钟、领域首轮8小时。

[预算审阅模板](budget_review.template.json)目前无法通过冻结；未检查完成的字段保留null。模板不代表预算预约。

## 主代理审阅后的服务器调用顺序

工作目录为`/home/yxsong/research_radar`。先将审阅通过的新代码、测试和填写完成的预算文件部署到该工程。以下每步均为独立阶段；保留所有阶段产物。

```bash
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.rebuilt_public_runs freeze \
  --rebuild-plan results/agent_feedback/rebuild_20261130_v2/plan.json \
  --budget-review results/agent_feedback/rebuild_20261130_v2/evaluation_preparation/budget_review.json \
  --output-root results/agent_feedback/rebuild_20261130_v2/public_recheck_v1

PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.rebuilt_public_runs probe \
  --protocol results/agent_feedback/rebuild_20261130_v2/public_recheck_v1/protocol.json \
  --gpus 0,1,2,3

PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.rebuilt_public_runs generate \
  --protocol results/agent_feedback/rebuild_20261130_v2/public_recheck_v1/protocol.json \
  --gpus 0,1,2,3

PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.rebuilt_public_runs analyze \
  --protocol results/agent_feedback/rebuild_20261130_v2/public_recheck_v1/protocol.json
```

`freeze`只读取控制材料、代码和模型资产，不读取问题或gold。`probe`和`generate`只读取问题。四臂完整输出、终态作业、实际配置、顺序和token计数完成绑定后，`analyze`先重放全部8,000条轨迹；重放通过并再次核对绑定后才读取固定留出答案。未完成问答留在分母中。

初始`public_recheck.template.json`中的直接`inference generate`命令只说明候选参数，正式运行使用本页的控制入口。该设计快照中的空哈希及命令不构成可执行绑定。

## 预算、调度和失败处理

每臂短测上限300 GPU秒，完整评价上限9,000 GPU秒；实际停止期限提前35秒，保留TERM/KILL清理余量。全阶段候选上限10.5 GPU小时。历史四臂完整公开评价合计6.615563 GPU小时，作为耗时参考。

阶段控制器全程持有项目`jobs/budget.lock`，确认其他项目作业全部终结后才准入。每个独立监督进程继承同一预算锁描述符，在控制器退出后继续保留预算准入锁和本任务截止时间。监督器只终止自己创建的子进程组，每5秒记录实际运行账本；不接受外部PID。已有GPU占用或恢复状态异常时不启动任务。

四臂可以在四张空闲卡并行，也可以用较少的已确认空闲卡分批执行。输出、日志、作业和完成标记均使用新命名空间且禁止覆盖。首次作业登记采用完整临时文件和原子无覆盖发布，避免并发账本读取半截JSON。

阶段失败保留已有记录，不产生成功完成标记，也不自动重跑。发生中断时先审阅作业终态和实际费用，再决定是否在新的命名空间登记一次新的运行。后续同状态任务与有限雷达任务另按原设计接续，本入口不启动这两项工作。

## 输出与统计

新结果目录包含`protocol.json`、`freeze_record.json`、两阶段start/complete标记、`probe/`、`predictions/`和`analysis/`。四个评估臂均显式绑定模型SHA、推理配置、作业UID/命令/GPU、运行耗时和覆盖范围。

`analysis/summary.json`给出两训练种子平均C−A、按问题重采样5,000次的95%区间、每个种子的配对比较、任务完成、无效调用、改正/退步数、token成本及原任务分组的描述结果。两组续训共享I与语料，统计单位保持2,000个问题；评价集标记为项目固定留出集。`question_results.private.jsonl`保留离线核查字段。

CPU合成测试覆盖完整四臂配对统计、部分覆盖拒绝、训练/备份与模型身份、金标准读取屏障及硬链接别名、运行配置/执行器变化、共享预算锁、原子作业发布、独立监督器的成功/截止退出、不覆盖记录。所有测试均标记`cpu_fixture`，真实CLI拒绝这类记录。测试文件不包含真实逐题数据或模型。

```bash
python3 -m unittest tests.test_rebuilt_public_runs tests.test_rebuilt_public_analysis -q
```

服务器实际模型加载、8题短测、完整四臂推理和最终准确率仍待新模型验收及主代理评审后获得。本地测试结果只说明控制和统计逻辑通过CPU合成验证。
