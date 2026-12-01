# 新模型同状态评价接续

更新：2026-12-01。主代理代码审阅、本地/Linux各27项CPU测试、138条历史状态预检及新A1两状态GPU短测均已通过。正式评价已按固定顺序启动，见[当前运行](../same_state_recheck_v1/README.md)。以下保留运行设计；原准备记录中的pending字段描述冻结前状态。

## 研究问题与固定比较

本项评价研究：A和C从相同的实际执行历史出发，在正常状态和偏离状态中各自能否完成问答。主结果为偏离状态下两续训种子平均的C−A；同时报告正常状态的C−A，以及两者之差。状态来自固定新I在原2,400题池上的完整采集，四个新A/C使用相同状态集合。

原`same_state.py`、`same_state_cohort.py`和`same_state_analysis.py`继续承担状态恢复、配对构造、资格判断与统计。原设计和题池保持冻结。正常／偏离状态分别使用`clean`／`divergent`标签，两者共享剩余调用预算`24 - shared_prefix_calls - 1`；接续另有2048生成token，完整历史计入8192上下文。每次生成最多192 token，batch=1，贪心解码，BF16，SDPA，推理种子20261003。

固定题池使用原顺序，分为两个1,200题片段采集；采集保持batch=8。所有合格状态对全部纳入，每题最多一对。构造依据固定I轨迹与参考程序/答案，接口不接受A/C结果；零合格状态时保存完整选择账本并报告不可估计，保持原题池规模。

## 新增实现

| 新文件 | 作用 |
|---|---|
| `experiments/agent_feedback/rebuilt_same_state_runs.py` | 五模型验收与身份冻结、阶段调度、预算、完整采集、状态集合绑定、重放及原分析CLI入口 |
| `experiments/agent_feedback/rebuilt_same_state_inference.py` | 从新映射加载A/C，先恢复全部状态并核对精确提示token，再按原生成循环接续 |
| `tests/test_rebuilt_same_state_runs.py` | CPU合成全流程与控制边界测试 |
| `tests/test_rebuilt_same_state_inference.py` | CPU合成接续、预算、token计数与重放兼容测试 |

新控制层只调用旧文件中的稳定接口，并复用已经冻结的公开复核工具中的身份、路径、GPU空闲、原子写入及进程清理函数。它没有修改公开复核入口或其协议。

正式输出使用独立目录`results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1/`。所有探针、状态、选择账本、预测、运行记录及分析均写入该目录；作业使用独立名称。四个语义标签对应新A1/C1/A2/C2目录，I对应新I目录，具体权重SHA在实际冻结时核验。

## 审阅后的运行顺序

所有步骤使用`yxsong`普通账号、工程`/home/yxsong/research_radar`及`.venv/bin/python`。`PYTHONHASHSEED=20261003`必须保留。新入口会核验受管Python3.10、实际包导入位置/版本、执行器、基础模型、五个检查点及备份、全部相关源代码和原题池元数据。

1. **freeze**：核对当前账本，完成`budget_review.json`后冻结独立新计划。此阶段不读取问题、答案、旧逐题轨迹或状态。
2. **prepare-probe**：在原Linux开发归档的全部138条状态上重新执行恢复与目标token预算预检，固定取原顺序第一对。此离线步骤明确读取旧开发参考资料。Linux归档SHA固定为`b98b269c…459b79`，不覆盖136条macOS历史fixture。
3. **probe**：新A1接续上述两条状态，最多300 GPU秒。完整输出及实际生成/执行通过重放后进入下一步。
4. **freeze-collection**：冻结新I采集配置及前序证据。
5. **collect**：新I完整生成原2,400题，两个片段各最多1.5 GPU小时；此生成阶段只读取问题。
6. **cohort**：验证两片完整覆盖及所有轨迹重放，再进入参考资料参与的离线构造；保存全部2,400题选择账本、全部合格状态及精确提示token SHA。四臂接续前冻结最终状态集合。
7. **resume**：四个A/C按相同顺序接续全部状态，每臂最多1.5 GPU小时。输入仅含实际历史、状态摘要及预算。
8. **analyze**：四臂全部完成后验证完整覆盖、绑定和实际执行，调用原`same_state_analysis` CLI完成评分及统计。其bootstrap保持5,000次、seed=20261018，每次保留同一问题的两种子和两条件。

示例命令仅用于审阅后的实际接续，尚未执行：

```bash
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.rebuilt_same_state_runs freeze \
  --output-root results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1 \
  --budget-review results/agent_feedback/rebuild_20261130_v2/same_state_preparation/budget_review.json

PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.rebuilt_same_state_runs prepare-probe \
  --plan results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1/plan.json
```

后续命令保持同一`--plan`，阶段依次为`probe`、`freeze-collection`、`collect`、`cohort`、`resume`、`analyze`。GPU阶段可显式附加`--gpus 0,1,2,3`，并根据当时空闲情况选卡。不要将内部`child`或`supervisor`作为独立运行入口。

## 预算与证据完整性

同状态总上限保持**9小时5分钟**：探针300秒、采集3小时、四臂接续6小时；项目总上限72 GPU小时，另保留领域首轮8小时。预算模板中的账本增量和审阅时间保留空白，实际核对后另存为`budget_review.json`。本轮公开复核和重建的真实耗时从公共账本继续累计。

阶段启动前核对所有项目作业终态及GPU空闲状态。阶段控制器持有共享预算锁，独立监督进程继承该锁并管理本臂截止时间；控制器退出后已启动监督器仍保留锁和清理职责。仅停止自己创建的子进程组，截止时间提前35秒以留出停止余量。既有占用不触发停止或重置。

原始文件、同轮旧记录和失败部分均保留。输出存在、部分覆盖、缺失臂、配置变化、重放失败或预算不足均阻止后续阶段；代码不自动重试。执行绑定还核对完整cohort清单、所有合格ID、状态SHA、提示SHA和源采集SHA，防止在接续前漏掉状态对。

CPU合成测试以`cpu_fixture`标记，正式入口拒绝此类身份。测试覆盖真实原构造函数的合成全流程、共享状态与预算、四臂完整性、gold硬链接隔离、缺失模型/绑定、删除状态对、不覆盖记录、零合格状态以及原分析统计接口兼容。

```bash
python3 -m unittest tests.test_rebuilt_same_state_runs tests.test_rebuilt_same_state_inference -q
```

待实际执行取得的材料包括：新的运行身份与预算冻结、服务器Linux状态/token复核、两状态模型短测、新I完整采集、最终合格状态数、四臂接续和统计结果。当前公开评价成绩没有参与模型、题池或状态选择。
