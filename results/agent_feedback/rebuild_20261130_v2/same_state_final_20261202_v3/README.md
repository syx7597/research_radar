# A2固定尾段最终完成版本

日期：2026-12-02。已完成服务器29项CPU检查、2637条来源重放和实际冻结，三卡尾段已启动。随后本机到SSH端口22连接超时，当前终态待回连核实；最后本地17／12／22行是旧快照。仅停止了失联的本地同步／复算监听器，未发送远端任务停止指令。

本次保留全部V1／V2记录，补齐A2尚缺的219条独立状态。三张卡分别运行原状态区间`[494:568]`、`[568:642]`、`[642:714]`，生成74、74、72条，共220条。原A2前495条全部保留；新生成的首条494只作重叠诊断，固定舍弃。其余三臂复用已有完整片段，最终仍为357题、每臂714条、四臂2,856条。

模型、权重、原状态和提示、batch1、贪心解码、BF16／SDPA、调用及token预算均沿用原版本。控制器复用冻结V2的来源验证和单次账本快照，以及原`resume_rows`、分片重放／拼接函数和分析CLI。V2整体失败的状态保持，分别核对三个成功尾段与A2的失败作业及495行前缀。

## 费用与停止规则

- 历史实际同状态费用固定为 **32,667.667358 GPU秒**，原32,700秒阶段上限和失败记录保留。
- 本次新增额为三张卡**共享5,400 GPU秒**；不把V2未用余量加入本次额度。
- 历史实际与本次费用分别报告并相加。本次分配下累计实际最多38,067.667358秒。
- 项目总额继续为72 GPU小时，并保留领域首轮8小时。

新阶段一次取得项目共享预算锁，先登记全部三个reserved作业，再启动独立监督进程。作业快照全部读取后再取当前时间计费；共同余额预留`active_count × 35秒`停止余量。加载、验证、实际推理和失败均计费。监督器只停止自己创建的推理进程；失败保留部分产物，不自动追加任务。

## 文件与核验

新入口：`experiments/agent_feedback/same_state_final_runs.py`。

| 产物 | 含义 |
|---|---|
| `plan.json` | `same_state_final_plan_v3`：固定三片、模型／源码／来源SHA、历史费用和新增预算 |
| `tails/A_20261004.slice_{0,1,2}.jsonl` | 三片真实生成结果，含固定重叠行 |
| 对应`.runtime.json` | `same_state_final_tail_runtime_v3`，记录真实完成状态和区间 |
| `tails.complete.json` | 精确绑定3预测、3runtime、3真实job，共9件 |
| `assembly_manifest.json` | `same_state_final_assembly_v3`，逐片记录源SHA、完整行数、全局起点和固定`take`区间 |
| `execution_binding.json` | 兼容原分析入口，明确`derived_from_fragments=true` |
| 根目录四臂`.jsonl`／`.runtime.json` | 全量拼装轨迹和显式派生runtime；原失败job不改写为成功 |
| `analysis/summary.json`及私有逐题结果 | 原同状态分析CLI产物 |
| `analysis.complete.json` | 绑定两个分析文件，记录历史、本次及合并实际费用 |

A2的四个有序fragment固定为：V2`[0:495]`、新片0`[1:74]`、新片1`[0:74]`、新片2`[0:72]`。C2继续使用V1`[0:567]`加V2`[1:148]`。重叠行是否相同单列记录，不影响保留哪一条。合法失败预测也保留。

原状态及来源参考为：

- `same_state_recheck_v1/cohort.states.jsonl`及`cohort.json`。
- `same_state_final_preparation_20261202/source_audit.json`：主代理双端核对的22项来源SHA及精确费用快照。

所有旧记录保持原位置。只有三个新尾段全部完成、四臂装配和重放全部通过，才调用原分析CLI读取参考答案。镜像和独立逐行装配／统计复算由主代理另行执行。

## 主代理审核后的命令

从`/home/yxsong/research_radar`以普通账号`yxsong`执行：

```bash
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.same_state_final_runs freeze
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.same_state_final_runs run
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.same_state_final_runs assemble
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.same_state_final_runs analyze
```

四步显式执行，没有自动重试。运行中保留实际解释器、普通账号、固定输入、空闲GPU与实时预算检查。

核心20项CPU测试通过，涵盖固定三片、两个重叠取舍、所有失败行保留、完整装配、共享预算和停止线、历史费用、域内额度保留、缺片拒绝、不覆盖及fixture隔离。另据主代理回报，独立逐行复算5项、领域V3准入4项测试通过。源码交付后停止修改，实际来源核验、冻结和模型运行以主代理的新记录为准。

## 回连后的接续

先检查原driver、三片job与完整分析终态，随后恢复镜像及独立复算，保持现有运行目录和所有源记录。复算通过后执行`python3 scripts/same_state_final_20261202/export_report.py`，生成报告、CSV与论文表格。当前本地缺少完整分析及独立复核，导出器只返回pending，尚无新成绩文件。
