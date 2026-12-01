# 雷达域内首轮实验恢复审阅

日期：2026-12-01。审阅身份：AI主审＋独立AI子agent核查。本文记录代码、配置、协议及聚合材料的只读审阅；未访问服务器、运行GPU或读取真实逐题答案和模型预测。服务器CPU检查由主代理实施，以下单独列明。真人来源核验保持实际完成记录。

**结论：既定域内A/C方案和数据准备可以接续。新账号配置与训练导入适配已完成；实际GPU启动还需要当前项目总账、同状态结果复核和受监督运行绑定。** 原训练、构造及评分核心可以保留。最终24＋12题继续遵守开发方案固定和真人来源核验要求。

## 已完成与待完成

| 项目 | 本次核查结果 |
|---|---|
| 固定领域材料 | 576条合成训练题、108条开发题、24基础题及12组合题已有冻结入口 |
| 初始准备 | `initial_v5/preparation.json`登记576条，每遍138,883监督token、1,301,215输入token，最长3362 |
| 旧准备绑定 | 本次核对其绑定的13项源码、分词器及汇总文件，SHA全部一致；没有重新读取训练或评价逐题内容 |
| 新配置 | 主代理已生成`configs/restart_20261201_v1/`下7项配置，修改账号、运行标识、输出模型路径及准备状态，保留原训练参数、数据、预算和旧领域账本路径 |
| 导入适配 | 已新增`training_entry.py`，优先导入已安装HF datasets 5.2.0，再执行原域内训练模块 |
| 服务器CPU验证 | 主代理报告完整576条准备验证和2样本Trainer数据加载通过；未加载预训练权重、无前向/优化步骤、CUDA未初始化。记录为`results/radar_domain/restart_20261201_v1/cpu_loader_check.json` |
| 本次CPU验证 | 预算与合成评价15项测试通过，0.088秒；属于控制与评分逻辑检查 |
| 当前运行准入 | 新准备清单明确`ready_to_launch=false`；公开同状态仍在运行，域内GPU没有启动 |
| 最终参考身份 | 36题独立AI复核已完成；真人核查仍待落实，AI结果不登记为真人完成 |

根据主流程当前记录，公开模型重建与四臂复核已完成，平均增量为4.725个百分点；同状态评价排在域内训练之前。本审阅没有重新测量该公开结果。

## 准确入口与最小适配

原生产链是`table_training → table_inference → table_evaluation`，当前应接续这条表格工具链。历史`interface_pipeline`、`coverage_*`及直接迁移探针属于已完成的其他阶段。

| 入口 | 核查与处理 |
|---|---|
| [`table_runtime.py:64`](../experiments/radar_domain/table_runtime.py#L64) | 实际UID与配置`runtime_user`核对，并拒绝root/ubuntu。它接受`yxsong`，无需把旧核心中的默认值逐处改写 |
| [`table_training.py:397`](../experiments/radar_domain/table_training.py#L397) | 训练配置接受普通账号；新A/C共享同一I_domain、配对准备和训练设置。原CLI继续使用 |
| [`table_inference.py:202`](../experiments/radar_domain/table_inference.py#L202) | 从配置读取账号、adapter及真实训练结果，完整数据身份保持。新7配置已覆盖I开发、I训练集、A/C开发 |
| [`training_entry.py:17`](../scripts/radar_restart_20261201/training_entry.py#L17) | 新适配器排除工程根目录的`datasets`遮蔽，检查安装来源与版本，并固定转交`experiments.radar_domain.table_training` |
| [`prepare.py:22`](../scripts/radar_restart_20261201/prepare.py#L22) | 生成独立新配置及准备清单；不生成最终评价配置，不申请GPU预算 |
| `table_training verify` | CPU复核已有准备；实际训练输入仍来自原`initial_v5` |
| `table_training preflight/train` | 分别完成CUDA设备检查和预算内真实前向／反向短测、正式优化 |
| `table_inference preflight/generate` | 只加载所属问题及目录；保存完整模型答案、事件和实际token |
| `table_training prepare-continuation` | 仅接收完整576题真实I_domain轨迹及真实训练证明，构造A/C匹配语料 |
| `table_evaluation score/compare` | 重放完整轨迹，核验A/C训练与生成身份，报告分组和配对结果 |

新工作目录为`/home/yxsong/research_radar`，解释器为`/home/yxsong/research_radar/.venv/bin/python`。原域内核心没有将`/usr/bin/python3.10`或`/home/syx`写死；相对路径以工程根目录解析。训练通过新`training_entry.py`启动，其他命令使用同一受管解释器。旧公共模型重建的`train_entry.py`固定转交`train_sft`，不能作为域内训练入口。

新适配器解决了实际导入问题。它本身尚不承担账号、精确解释器、全项目预算或阶段依赖准入：这些信息需要在独立外层运行记录中绑定。旧预检证据有效900秒，不能沿用本次CPU检查替代实际CUDA和模型短测。

新配置的I_domain从固定官方Qwen2.5-3B-Instruct基座开始；其A_domain/C_domain从领域I续训。公共KQA的I/A/C检查点用于公开研究，不代替领域I。

## 启动前的阻断点

### 1. 项目总账仍需外层接续

[`table_job_budget.py:17`](../experiments/radar_domain/table_job_budget.py#L17)固定领域首轮8小时，并把项目历史累计写为24.192471。当前同状态阶段启动前累计已为36.544826小时，后续费用仍在增加。旧模块的72小时判断不能代表当前项目余额。

最小处理是保留旧领域账本和8小时限制，新增外层准入与监督：使用当前跨任务累计基线、公共jobs账本增量和其他账本增量核对72小时，持有共享`jobs/budget.lock`，登记所有领域预检与正式任务费用。若领域任务写入公共jobs总账，旧领域账本只承担8小时分项限制，费用不再次加入项目总账。独立监督进程应继承预算锁并管理截止时间，失败与加载开销计费，保留部分产物。

本地旧领域账本当前不存在，这不证明服务器费用为零。实际启动时必须核对远端账本和未终结作业。本报告不创建或修改账本。

### 2. 公开同状态完成与独立复核尚待到位

当前顺序要求先整理公开同状态结果，再进入域内训练。新的外层冻结与启动应核对同状态`analysis.complete.json`、完整四臂／cohort绑定及`parent_result_review.json`的passed状态和对应文件SHA。实施审阅或“作业启动成功”不能代替结果复核。该门槛只检查研究流程完整性，不按收益方向选择是否保留数据。

### 3. 开发决策与最终评价准入尚需固化

原推理／评分CLI没有读取“开发方案已固定”或“36题真人来源核验已完成”的记录。CLI可执行和研究准入是两项条件。接续控制应在最终生成前绑定开发决策、配置及A/C检查点；最终评分前检查36题逐题真人核验工件。当前7项新配置不包含最终24／12题运行，边界正确。

### 4. 实际模型短测及自然失败仍待获得

CPU数据加载通过说明训练入口和准备格式可衔接。真实最长样本forward/backward、正式I_domain训练、自由轨迹的失败数和可恢复对数仍需实际GPU运行。未形成有效恢复对时保存选择账本，依原计划结束该轮；不以人工fixture补充模型失败。

## 保留的数据、训练及评价条件

冻结入口为：

- 基础划分：`data/radar_domain_recovery_v2/frozen_20261107/split_manifest.json`，SHA `c99481974f3906b4673a7d14bc58b8925be66362f5d905caf821b47d4f871952`。
- 任务契约：同目录`task_contract.json`，由基础划分绑定。
- 组合补充：`data/radar_domain_recovery_v2/compositional_supplement_20261108/manifest.json`，由对应summary登记。
- 初始训练准备：`data/radar_domain_recovery_v2/runtime_readiness_20261108/initial_v5/preparation.json`。

训练仅使用576条合成题；开发108题中的96条合成题与12条真实题分开报告。基础24题与组合12题共享四个来源家族，分别统计，保持原目录、顺序与分母。36题及其参考不能进入训练、恢复构造或开发方案选择。

原领域上下文为**16,384**，调用上限24、每次生成192、总生成2,048；公共实验的8,192上下文不应覆盖领域配置。I训练两遍、学习率1e-4；A/C各一遍、学习率5e-5；LoRA rank16/alpha32/dropout0.05，batch1、梯度累积8。第一配对种子20261003，数据顺序种子20261108。A/C每臂匹配138,883监督token，其中普通成功目标69,442、配对后缀69,441，保留完整输入。

基础24题沿用5,000次问题配对bootstrap、seed=20261107；组合12题单列计数，来源相关性在解释中保留。开发收益的数值阈值尚未登记，不应直接套用公开实验的阈值；开发证据用于决定是否值得同方案配对复现，最终题不用于反向修改设置。

## 原预算与建议顺序

| 任务 | 原单项上限 |
|---|---:|
| I_domain训练 | 2 GPU小时 |
| 完整576题I失败采集 | 1 GPU小时 |
| A_domain、C_domain续训 | 各1 GPU小时 |
| 每个开发／最终生成任务 | 0.25 GPU小时 |
| 每个CUDA预检 | 60 GPU秒 |
| 领域首轮总额 | 8 GPU小时 |
| 项目总额 | 72 GPU小时 |

当前7项配置的单项上限合计5.75小时，7次CUDA预检另计7分钟，共5.866667小时；后续四项固定评价及四次预检再占1.066667小时，整套原配置上限合计6.933333小时。它们均包含在领域8小时中；剩余空间用于已登记的实际启动开销或失败处理，不自动授权重复训练。

建议顺序：

1. 保持当前同状态采集与接续运行，完成分析、完整性核验及独立复算。
2. 核对最新项目与领域账本，登记新外层运行身份、共享锁和停止规则；冻结现有7项配置及准备／代码SHA。
3. 使用空闲GPU完成新I的CUDA预检、最长样本前向／反向短测和正式训练；实际模型身份与费用保存到新目录。
4. I在108题开发集上完整生成，分别诊断合成与真实任务；随后完成576题训练集失败采集。
5. 复核真实失败覆盖、可恢复对数与排除原因，构造配对语料；从同一I训练A/C，保留监督量和顺序核对。
6. A/C完整开发比较，登记方案及检查点决定；是否追加同方案种子取决于开发证据及剩余预算，不自动启动。
7. 完成新36题真人来源核查；旧96题中的24题抽查另行记账。固定模型后分别完成24题基础评价与12题组合评价，形成应用结果并收束。

本轮审阅在上述结论处交付。新配置、训练导入适配和CPU加载验证已经完成；全项目外层控制、实际GPU运行、开发决策及最终真人评分门槛分别保留其待完成状态。本文不新增训练算法、题集或研究分支。

## 同日接续实现交付

在上述审阅后，按主代理追加任务新增[`restarted_runs.py`](../experiments/radar_domain/restarted_runs.py)，仅提供`freeze`与固定7项`run --task`入口；内部child/supervisor负责既定任务执行。原`table_*`、新7配置、原数据及账本均保持。

冻结与每次启动均要求完整同状态分析及对应独立复算passed。若该结果包含操作性补跑，则重新核验补跑准入、原三臂及失败记录、补跑脚本和完整结果链；原sequence保留failed时，以经过核验的分析完成和补跑证明准入。运行绑定包含真实普通账号、受管解释器、源代码、配置、基础模型及训练准备。

每个任务在一个外层受监督进程组中依次执行CUDA预检和主任务，计入公共jobs账本并持共享预算锁；旧领域账本继续限制8小时，其费用不二次加入项目总账。外层按当前登记的跨任务基线及增量核对72小时，同时限制领域累计8小时。worker退出后仍检查同组后裔；清理完成前保留账本和预算锁。

本地22项CPU合成测试全部通过，包括独立复核与补跑证明门、固定配置、7项显式任务、费用／锁／调用身份、部分产物保留，以及worker先退出且孙进程忽略TERM时的完整进程组清理。独立AI代码复核通过。记录见[`controller_review.json`](../results/radar_domain/restart_20261201_v1/controller_review.json)。

控制层已经实现，真实运行绑定仍未冻结；未启动任何域内GPU任务。下一步由主代理审阅部署，等待同状态完整结果与复核工件后，先显式执行I训练，再显式执行I开发。配对数据准备与评分调用原CPU CLI；最终24／12题命令和真人评分准入仍留待开发决策阶段固化。

```bash
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.radar_domain.restarted_runs freeze
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.radar_domain.restarted_runs run --task train_I
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.radar_domain.restarted_runs run --task generate_I_dev
```

这些是审阅后的调用入口，本次没有执行。其余可选任务为`generate_I_train`、`train_A`、`train_C`、`generate_A_dev`、`generate_C_dev`；没有自动训练链或最终评价命令。
