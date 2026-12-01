# 固定同状态评价的分段完成方案

日期：2026-12-01。状态：实现与本地CPU审阅完成，交主代理部署及实际冻结；本实现代理未运行SSH或GPU。

1. 本轮只完成原357题、714条正常／偏离状态的四臂评价。
2. 原I、A1、C1、A2、C2权重、状态、提示和所有推理参数保持。
3. 原三臂已写出的有效连续前缀保留，源文件和超时作业均不覆盖。
4. 原A2准入失败和之后拒绝补跑的记录也保留。
5. 接续依据是状态序号、完整JSON、执行可重放性；不读取gold或筛选答案。
6. 全四臂完整装配及重放通过后，继续使用原同状态统计实现。

## 已由主流程核对的起点

| 臂 | 原连续有效行 | 真正待完成行 | 从完整pair开始 | 额外重叠行 |
|---|---:|---:|---:|---:|
| A_20261003 | 686 | 28 | 686 | 0 |
| C_20261003 | 570 | 144 | 570 | 0 |
| A_20261004 | 0 | 714 | 0 | 0 |
| C_20261004 | 567 | 147 | 566 | 1 |

原状态数714；新段生成行数依次28、144、714、148，合计1034。
装配时新使用1033行，C2重叠行只保留为诊断，最终仍取原第567行。
上述原行数会在实际freeze时重新从完整源文件验证。
不接受缺行、乱序、中间坏JSON或已有行身份不符的源文件。
当前实测源文件无破行；本版本不通过丢弃损坏行减少原有效前缀。

## 固定身份与范围

原目录：`results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1`。
新目录：`results/agent_feedback/rebuild_20261130_v2/same_state_completion_20261201_v2`。
新增控制器：`experiments/agent_feedback/same_state_completion_runs.py`。
实际账号：`yxsong`。
实际解释器：`/home/yxsong/research_radar/.venv/bin/python`。
`PYTHONHASHSEED=20261003`。
使用原A/C四标签与原模型映射，不新增模型、种子或训练。
保持batch1、贪心解码、BF16、SDPA。
保持原同状态8192上下文。
新增生成预算2048 token，单轮192 token。
每条状态的remaining_calls、历史及内部执行状态使用原冻结值。
tokenizer、源码和依赖身份继承原已验证执行绑定。
调用原`rebuilt_same_state_inference.resume_rows`进行接续。
每段加载原完整state及prompt身份，选取固定偶数起点后的完整pairs。
不会将较晚状态的历史截断或重置为新的问题。

## 预算与并发

原同状态累计：22820.72070837021 GPU秒。
同状态总额：32700 GPU秒。
本轮共同余额：9879.279291629791 GPU秒。
领域首轮继续保留8 GPU小时。
项目总额继续为72 GPU小时。
项目账本沿用24.205480915484326小时基线、85223.37118554115秒账本基线。
其他账本增量沿用0.0010921646000002106小时。

新阶段一次取得项目`jobs/budget.lock`，固定四段任务后再启动。
四个独立监督进程继承同一锁描述符。
所有新GPU作业进入同一agent jobs总账。
原collect、probe与三臂失败的实际费用全部继续计入32700秒。
预算读取先收集全部作业行快照，再读取当前时间，避免旧now竞态。
终态费用按实际起止时间，进行中费用按该快照后的now计算。
四段共享余额，不按臂隔离未用完额度。
每个独立监督器都有以整池时长为上界的自身deadline。
共同池另按当前active_count乘35秒预留停止余量。
触及共同余量时停止自己拥有的推理进程，并保存实际费用与部分结果。
不增加上限，不自动再次运行失败段。
预算不足形成不完整结果时不评分、不减少分母。

## 固定文件协议

`plan.json`：schema `same_state_completion_plan_v2`。
包括source_v1、原plan/execution binding SHA、原cohort及states SHA。
包括四臂固定prefix行数、pair_start、skip_overlap及GPU分配。
包括完整inputs_sha256、模型映射、环境、预算与原统计源码SHA。
保留`pool.manifest_sha256`，供原分析CLI读取。

`sequence_status.json`：新阶段运行状态，与原failed状态分开保存。
阶段为frozen、running_segments、segments_completed、assembled、analysis_completed或failed。

`segments/<arm>.jsonl`：原接续函数生成的固定尾段，保留全部生成行。
`segments/<arm>.runtime.json`：schema `same_state_segment_runtime_v2`。
记录原状态区间、真实行数、开始状态SHA、模型与binding SHA及实际token计数。
每段另有真实新job记录，旧job继续为failed或不存在。

`segments.complete.json`：四个新段全部成功后形成。
`outputs_sha256`精确覆盖四段prediction、runtime、job共12件。

`assembly_manifest.json`：schema `same_state_assembly_v2`。
`source_states={path,sha256}`、`source_cohort={path,sha256}`。
`arms[arm].prefix={path|null,sha256|null,rows}`。
`arms[arm].segment={path,sha256,rows}`。
`arms[arm].pair_start`为原全状态序号。
`arms[arm].skip_overlap`为0或1。
`arms[arm].selected_suffix_count`为真正追加行数。
`arms[arm].assembled={path,sha256,rows:714}`。
装配规则固定为`original_rows + segment_rows[skip_overlap:]`。
重叠行与原行是否一致单列诊断，不改变取舍。
原已完成行逐字段相等地保留；源字节和源SHA另行保留。

新根目录`<arm>.jsonl`：完整714行装配轨迹。
新根目录`<arm>.runtime.json`：schema `same_state_assembled_runtime_v2`。
必须有`derived_from_fragments=true`与`fragment_sources`。
保留原分析CLI需要的status、arm、states、versions、binding_sha256、predictions_sha256。
它是派生完整性记录，不冒充原单次GPU作业成功。

`execution_binding.json`：沿用兼容schema `same_state_execution_binding_v1`。
明确`derived_from_fragments=true`，原完整states/cohort保持引用。
inputs_sha256包含装配清单、完整预测、所有原前缀与新段及源码。
先写完整预测和装配清单，再写binding，最后写派生runtime，避免hash循环。

`analysis/summary.json`和`analysis/question_results.private.jsonl`：由原analysis CLI生成。
`analysis.complete.json`：绑定原分析源码、装配、binding、四臂runtime和两个分析产物。
新结果说明原单臂5400秒运行曾超时，本轮是共享总额内的分段执行修订。

## 最小入口

`freeze`：真实环境核验、原文件封存、前缀重放、精确余额检查、冻结新plan。
`run`：只启动固定四段，不自动修改预算、batch或状态集合。
`assemble`：要求四段真实完成，重验原源及新段，固定规则装配完整四臂。
`analyze`：完整四臂重放通过后调用原分析CLI。
内部`supervisor`与`child`只能由登记父进程、固定plan及继承预算锁调用。

根代理负责远端取证、镜像、逐行装配复核及独立统计复算。
本实现工作仅在本地使用CPU合成夹具，不运行SSH或GPU。
本地和服务器各43项相关CPU检查通过；原1823行已在服务器重放后纳入固定计划。四臂完成状态与最终成绩以运行、重放和独立复算工件为准。

## 实现验收与运行入口

核心34项CPU合成测试通过，另有独立预算与代码审阅。
测试包括原前缀优先、奇数边界重叠、全714状态装配、共享池及新now快照。
还验证四段全部预约、缺失作业拒绝、源文件不覆盖、派生runtime及原统计接口。
预检与代码审核记录见本目录`implementation_review.json`。
当前核心源码交付后保持不变，由主代理核验服务器身份和真实来源后冻结。

```bash
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.same_state_completion_runs freeze
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.same_state_completion_runs run
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.same_state_completion_runs assemble
PYTHONHASHSEED=20261003 .venv/bin/python -m experiments.agent_feedback.same_state_completion_runs analyze
```

四条命令依次明确执行；`run`只运行本次固定四段，失败不会自动追加任务。
实际`freeze`会重放原1823条保留记录；`assemble`会再次重放原前缀和新段。
`analyze`要求完整2856条保留结果，之后才由原分析CLI读取参考答案。
独立镜像及装配／统计复算由根代理另行执行，其passed工件供后续领域准入使用。
