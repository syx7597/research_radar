# 小模型知识问答恢复监督与有限雷达应用

**最新研究稿**　[90页论文、成果摘要与答辩准备](thesis/revisions/20261230_advisor/README.md)已根据[导师视角审阅意见](thesis/revisions/20261230_advisor/导师视角审阅与修改记录.md)修订。新增[12,000条完整问答轨迹的复核](results/agent_feedback/free_path_review_20261230/README.md)，并在第五章区分雷达资料阅读、自主查询和给定历史接续。另见[雷达交叉核验](results/radar_domain/cross_review_20261230/README.md)、[开题v8](thesis/proposal/README.md)与[后续安排](docs/ROADMAP.md)。

**新增实验**　[多步依赖图复用配对训练](results/agent_feedback/dag_training_20261230/README.md)已启动。用同一恢复模型分别学习图复用与跳步保序匹配的完整接续目标。主结果为交换分支顺序后能否在最少调用内按参考依赖答对。

以下日期段落保留前期成果与安排。

**2026-12-13 六模型实验与完整问答补测已结束。** 新 280 题的同状态偏离接续，C 相对 E 提高 30.00 个百分点。原 2,000 题从头问答补测提高 4.15 个百分点。21 个作业全部完成并复算，四卡已释放。见[研究结论](docs/ACE_RESULTS_20261213.md)、[79 页论文](thesis/revisions/20261213/README.md)、[中英文小论文](papers/recovery_short_20261213/版本说明.md)和[运行核验](results/agent_feedback/ace_20261212_v1/README.md)。

## 以下保留前期记录

**2026-12-01统一题目与主线：《基于执行反馈的知识图谱问答方法研究》。** 恢复监督方法与公开实验为主体，雷达作为同一方法的专业技术资料应用案例。当前开题 v7 为7页，论文采用六章正文加应用材料附录，见[当前开题报告](thesis/proposal/README.md)、[论文主线](docs/THESIS_ROUTE_REVIEW.md)和[执行计划](docs/ROADMAP.md)。

**已有主要结果：** 固定2000题项目留出评价中，两个续训种子分别由78.25%提升到82.90%、79.25%提升到84.10%；预先固定的平均增益为**+4.75个百分点，题目配对95%区间[3.53,5.98]**。两轮共享初始模型和语料。414对可比历史的CPU诊断解释恢复目标构造，雷达条件表示的既有收益单独报告。

**最新复现结果：** 五个模型已重建并备份，四臂公开评价再次获得**78.775%→83.500%、+4.725个百分点**，见[结果与核查](docs/PUBLIC_REPLICATION_20261201.md)。

**同状态恢复验证已完成：** 357题条件集上，偏离历史平均正确率4.06%→39.50%，增量35.43个百分点；相对正常历史的额外增量20.59个百分点，95%区间[15.97,25.49]。全部2856条重放及独立复算通过，见[结果](results/agent_feedback/rebuild_20261130_v2/same_state_final_20261202_v3/report_exports/REPORT.md)。

**2026-12-12 新进展**　[74页论文审阅稿](thesis/revisions/20261212_ace/README.md)已补多步依赖图复用、结构覆盖与答案依赖分析，含六章、一个附录和34项引用。[中英文独立论文](papers/recovery_short_20261212/版本说明.md)已更新重建与同状态结果。前版[66页稿](thesis/revisions/20261212/README.md)保留。

[多步构造实测](results/agent_feedback/ace_20261212_v1/README.md)中，371个可交接状态上的图复用相对按序找回少用12.64%的追加调用，监督token减少12.72%。两法均在预算内完成371题。此前训练模型未使用这些多步目标。新增E组和独立2,000题候选池已准备，普通账号SSH未通过认证，尚无E模型成绩。三组来源已另作AI复核，真人数仍0。详见[当前进度和后续决定](docs/ACE_PROGRESS_20261212.md)及[运行入口](scripts/ace_20261212/README.md)。

## 已有实验与写作记录

以下日期段落保留对应阶段的事实与安排；当前执行顺序以上方入口和最新计划为准。

**2026-10-07：SSH恢复后，三路96题评价和双AI语义审阅已完成。** 本轮不训练模型，检验相同结构化证据的组织方式。所有任务使用`syx`，三卡并行，各96题；288条输出的身份、分词、解码、顺序和预算复核通过，输入未截断。原文路线1条回答达到768输出上限，保留计分。正式评价耗费0.147056 GPU小时，项目累计24.192471/72；模型任务已结束。

| 证据表示／各96题 | 正文正确（AI） | 原始联合正确 | 统一引用解析后联合正确 | 绑定错误题数 |
|---|---:|---:|---:|---:|
| raw：原文页 | 60 | 56 | 56 | 26 |
| flat：完整平铺记录 | 73 | 17 | 55 | 17 |
| bound：条件绑定表示 | 80 | 52 | 68 | 11 |

**2026-10-08：统一引用解析的事后强对照完成。** 只将实际输入中的精确记录编号映射到唯一来源页，不读取参考或改写正文；原始结果保留。49条flat和16条bound回答发生引用替换，两位非题目作者AI分别复审这65条，引用支持判定全部一致。统一解析后bound−flat为21胜8负、净增13题，6个来源组正增、2组持平；原始净增35题被明显缩小，仍保留限定场景下的优势。见[完整对照](results/radar_domain/coverage_v2_citation_sensitivity_v1/semantic_summary.json)。解析没有新增事实回答收益，也不是新的训练方法。

[语义汇总](results/radar_domain/coverage_v2/semantic_summary.json)显示，bound相对flat联合正确37胜2负、净增35，8个来源组均正净增，绑定错误17→11，达到[运行前门槛](results/radar_domain/coverage_v2/evaluation_policy.json)。两位非题目作者AI分别评价全部288条，主判完全一致；19条输出存在23项字段分歧，原判保留，裁决没有改变联合正确、正文正确或题级错绑结果，见[独立复算](results/radar_domain/coverage_v2/aggregate_review.json)。这仍不是人工金标。

**收益边界：正文只净增7题，不能把联合净增35题都说成事实推理提升。** [事后拆解](results/radar_domain/coverage_v2/posthoc_diagnosis.json)中，37个联合改善有29个原本两路正文都正确，主要改善在引用；正文配对为8胜1负。原始bound联合正确52/96低于raw的56/96；加入同一解析后为68/96对56/96，属于表示与后处理的组合结果。raw含额外未整理信息、上下文更短，也省去本批结构化读法整理，因此不能据此宣称普遍或同成本优于原文RAG。表示变化没有新增模型训练、图关系推理或单位计算，也不是恢复SFT的雷达迁移收益。

本批按先定范围建立8来源组、502条来源读法和96道AI参考题；主比较flat/bound使用相同E_sem，保留全部8,434次记录出现。两者共同排除原引文审计附件，不能称整个原文无损；4道检索缺页题仍计入96分母。[执行审计](results/radar_domain/coverage_v2/execution_audit.json)与[阶段决定](results/radar_domain/coverage_v2/stage_decision.json)完整保留成本和限制。bound相对flat输入token减少9.62%，但仍显著多于raw；不作通用效率或泛化保证。

**2026-10-23 已完成七章论文全文重写并编译为 64 页。** 中英文摘要与正文围绕研究问题、方法构造、实验成果和领域分析展开，包含恢复监督方法、配对训练结果、雷达接口适配与条件绑定表示，保留 26 条核对文献。见[新版 PDF（本工作区）](thesis/current/build/main.pdf)、[论文入口与构建方法](thesis/README.md)、[总源稿](thesis/current/main.tex)及[构建记录](thesis/current/manuscript_manifest.json)。

**2026-10阶段安排：实际来源核验与导师审稿。** 24题核验包已按8组×3类固定抽样准备，先独立作答后查看AI参考；[公开清单](artifacts/thesis_direction_review/radar_external_review_v1/manifest.json)记录人工完成数仍为0。公开2000题恢复SFT仍是核心方法证据；领域表示结果作为限定场景的辅助证据。不在本批题上继续改提示、改编码或追加训练，RL与语义偏好训练仍不进入队列。来源准备、首版超长失败、一次输入协议修订、旧开发GPU短测，以及此前迁移负结果，均见[完整阶段记录](docs/CURRENT_STATUS.md)及其原始报告。

## 阅读入口

当前方向和队列以[论文主路线](docs/THESIS_ROUTE_REVIEW.md)及[执行计划](docs/ROADMAP.md)为准；此前小算法论证和训练建议保留为历史，不再作为新路线前置条件。

| 文档 | 用途 |
|---|---|
| [论文整体路线](docs/THESIS_ROUTE_REVIEW.md) | 当前主线、方法贡献、六章框架和有限应用计划 |
| [公开方法子实验原计划](docs/THESIS_AGENT_PILOT_PLAN.md) | 保留Agent/SFT/RL与恢复训练的具体机制、对照和停止规则 |
| [执行计划](docs/ROADMAP.md) | 当前任务队列与六个月里程碑 |
| [此前小算法方法论证](docs/research/METHOD_FEASIBILITY_BRIEF.md) | 历史字段约束/负例假设，已停止作为当前入口 |
| [字段约束接口与覆盖检查](docs/research/SCHEMA_CONSTRAINT_BASELINE.md) | 已有技术基线C的范围、分词器核验与接入边界 |
| [字段约束500题对照](docs/research/SCHEMA_PILOT_RESULTS.md) | 实际收益、改错、成本与停止决定 |
| [雷达标注规范与模板](docs/research/RADAR_DATA_ANNOTATION.md) | 事实核验与独立问答分离、来源追踪待复核样例 |
| [雷达事实审阅与独立QA准入](docs/research/RADAR_REVIEW_WORKFLOW.md) | 12条事实审阅表、12道流程开发题、来源绑定与人工验收边界 |
| [查询修复完整验证](docs/QUERY_REPAIR_VALIDATION.md) | 两轮开发、完整官方val、强对照、误修改与成本 |
| [首轮最小验证结果](docs/MINIMAL_VALIDATION.md) | 历史排序实验与负结果 |
| [历史字段约束方向](docs/RESEARCH_DIRECTION.md) | 保留旧假设与停止理由，当前入口为论文主线 |
| [公开基准专项调研](docs/research/PUBLIC_BENCHMARK_REVIEW.md) | 数据协议、近邻方法、源码核验和公平比较 |
| [当前状态](docs/CURRENT_STATUS.md) | 实际数据规模、已实现内容及证据限制 |
| [训练就绪检查](docs/TRAINING_READINESS.md) | 已修复环境问题与开训前阻断项 |
| [仓库地图](docs/REPOSITORY_MAP.md) | 当前模块、历史成果和本地数据位置 |
| [数据与产物政策](docs/ARTIFACT_POLICY.md) | 公开范围、数据恢复和清理重建 |
| [开题原稿](docs/research/proposal.md) | 保留原结构；贡献表述以新研究方向审查为准 |

## 当前事实（2026-10-04）

**公开实验已完成。** 五路2000题留出推理于2026-10-04 22:44（北京时间）结束，22:51完成全部10000条轨迹/程序回放与统一评分，零回放差异，该阶段GPU任务全部结束。方法/统计在读取问题前冻结，全部预测保存后才读取答案。

| 项目留出2000题 | 首续训种子 | 第二续训种子 |
|---|---:|---:|
| A：普通轨迹SFT | 1565／78.25% | 1585／79.25% |
| C：恢复轨迹SFT | 1658／82.90% | 1682／84.10% |
| C−A | +4.65个百分点 [3.10,6.25] | +4.85个百分点 [3.35,6.40] |
| P：一次性程序基线 | 1523／76.15% | 共用同一P，无第二训练种子 |

主估计先在每道题内平均两组C−A，再按2000道题bootstrap：A平均78.75%、C平均83.50%，增益+4.75个百分点 [3.53,5.98]。它支持当前训练设定下的恢复续训增量，不是官方隐藏测试或普遍语义纠错能力的证明。C比A总推理token减少8.84%/4.17%，但生成token增加，且总token仍是P的23.64/24.72倍，不能宣称普遍更省或更快。见[完整留出结果](results/agent_feedback/holdout_v1_analysis.json)、[回放审计](results/agent_feedback/holdout_v1_execution_audit.json)及[阶段决定](results/agent_feedback/holdout_stage_decision_v1.json)。

以下保留同一500题开发集的全部对照；不与留出题混合统计。

| 方法 | 首种子正确数／准确率 | 第二续训种子 |
|---|---:|---:|
| P：一次性程序基线 | 376／75.2% | 未追加 |
| A：普通轨迹SFT | 392／78.4% | 386／77.2% |
| C：恢复轨迹SFT | 404／80.8% | 412／82.4% |
| B：A + RL | 390／78.0% | 未追加 |
| D：C + 同配置RL | 410／82.0% | 未追加 |

恢复训练C/A在两个续训种子中分别+2.4、+5.2个百分点，题目配对95%区间分别[-0.2, 5.0]、[2.2, 8.2]。首种子D/B为+4.0个百分点，区间[1.2, 6.8]，说明本轮RL后仍观察到恢复训练的对照优势；不能据此把全部差异归因于RL。

**停止扩展RL，主方法保留恢复轨迹SFT。** B/A为-0.4个百分点，D/C为+1.2个百分点；两者区间均跨零，均未达到原先的继续投入门槛。D/C总token还增加2.4%。本轮不再追加RL种子或调整奖励；这不证明所有RL方案不可行。见[阶段结论](results/agent_feedback/rl_stage_decision_v1.json)和[完整RL复核](results/agent_feedback/rl_paired_review_v1.json)。P训练表示与预算不同，且Agent总token远高于P，应报告质量与成本取舍。

错误诊断消融：将具体error/detail换成通用失败内容后，A/C首种子正确数392→394、404→405，第二种子386→387、412→413；差值+0.2～+0.4个百分点，配对区间均包含零。四组正常/遮蔽轨迹共4000条回放通过，但C有5条在首次遮蔽前出现分歧，其中3条原本从未报错；不能把全部变化归因于报错内容。没有证据支持“具体报错诊断带来稳定增益”，也不能据此否定恢复状态训练。保持原正常反馈作为主方案，不采用消融配置追分。见[诊断汇总](results/agent_feedback/feedback_diagnostic_summary_v1.json)。

第二轮A/C及首轮B/D各1000条轨迹均精确回放无差异，四组RL配对比较复算一致。第二轮A/C净增26题中，完成状态切换对应+23题、双方完成作答对应+3题；主要收益伴随格式错误和无效循环减少。62条变化案例AI预审发现部分答对路径仍有条件遗漏、绕过或实体替换，不能把答案正确等同于语义正确，更不能将AI预审直接转为训练标签。见[第二轮复核](results/agent_feedback/replication_review_seed20261004_v2.json)与[案例分析](results/agent_feedback/replication_case_analysis_seed20261004.json)。

正式RL前，两路固定16题、64轨迹、两次更新的短测均确认有效梯度和真实LoRA更新。随后首种子B/D各完成200更新、200个相同训练问题组、800条轨迹，分别有47/43个组产生有效学习信号；不是遍历全部4999个合格训练题。正式训练与dev于10月4日16:00（北京时间）全部结束，实际合计2.524 GPU小时，实验累计13.883/72 GPU小时，全部以syx执行。原始SFT权重未被短测或RL覆盖。见[短测](results/agent_feedback/rl_signal_v1_summary.json)、[RL冻结协议](results/agent_feedback/protocol_rl_paired_v1.json)及[完成记录](results/agent_feedback/rl_paired_v1_summary.json)。

机制诊断已收束；[五模型留出协议](results/agent_feedback/protocol_holdout_v1.json)于2026-10-04 20:29（北京时间）冻结，并在运行前推送仓库。留出推理共用6.885 GPU小时，累计22.641/72 GPU小时。固定P和两个续训种子的A/C，使用原正常反馈，不按结果重选模型或追加调参。下一步是整理公开方法章节、核验雷达事实并接通最小领域问答与来源链路。语义核验偏好训练继续暂缓。

- 公开KQA Pro：固定一个BART训练种子、5,000题监督数据；完成v1首次2000题检查及v2完整official val 11,797题评估。旧2000题在v2中仅作已见诊断；official val有历史使用，不能称hidden test。
- 当前图谱21,928条边、10,744个实体；RL过滤后保留11,432条边记录。
- train/dev/test 为4,277/582/542；SFT轨迹4,277条。
- 5,401题工具oracle检查通过，证明数据和工具自洽，不是模型正确率。
- 旧固定策略系统499题88.6%属于历史结果，不能作为新方法实验结论。
- 新公开实验固定5,000训练题、500开发题及2,000项目留出题；后者排除此前已用组件，仍不是官方隐藏测试集。见[冻结协议](results/agent_feedback/protocol.json)与[切分清单](results/agent_feedback/split_manifest.json)。
- 逐步执行与原整程序执行在5,500条金标轨迹上完全一致；训练/开发各有1条既有答案不一致，仅排除训练异常。4,999条训练轨迹通过真实Qwen分词检查。这些是基础设施验证，不是模型正确率。
- 新入口为`experiments/agent_feedback/`：共享初始SFT、同监督预算A/C续训、同模型程序基线、真实交互推理与GPU预算记录。GRPO运行短测已通过，原生工具循环预算见独立修订协议；正式初始模型与程序基线已训练并完成开发评测，恢复训练两次续训种子及一次配对RL对照已完成，当前保留SFT主方案。

2026-10-03第一阶段已完成：初始Agent SFT训练81.4分钟，程序基线训练42.1分钟；500题开发评测和5,000题训练轨迹收集均正常退出，累计约6.03 GPU小时（包括失败及运行短测）。全部模型任务使用`syx`，管理员未执行训练。

| 开发集500题 | 初始Agent（2轮SFT） | 同3B程序基线（3轮SFT） |
|---|---:|---:|
| 正确数／准确率 | 378／75.6% | 376／75.2% |
| 未完成作答 | 61 | 83 |
| 评测进程耗时 | 26.3分钟 | 4.5分钟 |
| 平均输入加生成token | 11,664 | 403 |

Agent相对程序基线纠正42题、改错40题，净增2题；差异0.4个百分点，配对bootstrap 95%区间为[-3.2, 3.8]，不能宣称可靠提升。Agent每轮重新处理历史，计入的输入加生成token约为程序方案28.9倍；这不是FLOPs比值。两者训练形式和预算不同，这只是初始模型与必要强基线的比较，尚未检验恢复训练增量。证据见[完整配对比较](results/agent_feedback/initial_vs_program_dev.json)。

已从5,000题自由生成中构造418组配对恢复样本，覆盖训练题8.36%，占659条通过回放验证的失败轨迹63.4%。418对已固定执行种子再次复核；另有两条因进程集合顺序产生的回放差异被原构造器排除，本轮保持排除并记录原因。恢复点是失败轨迹中首次偏离参考步骤的位置，不保证该步骤本身语义错误；414处仍可执行，4处被执行器拒绝。见[恢复对统计](results/agent_feedback/recovery_pairs.json)及[独立回放审计](results/agent_feedback/recovery_pair_audit.json)。

A/C对照已完成，从同一初始adapter出发，每组5,772条记录、788,534个监督token，其中一半来自配对后缀。418道配对题各复用7–8次；重复不算新增独立样本。两组题目、顺序、复用次数和监督量一致，输入量与计算量不相同。预算裁剪差异已量化，见[语料清单](results/agent_feedback/continuation_data.json)与[监督预算审计](results/agent_feedback/continuation_token_audit.json)。项目留出已在方法冻结后完成评分，此后不能再当作未见集调参。

SFT、八题交互推理和一步原生GRPO运行短测均已完成，见[运行检查](results/agent_feedback/runtime_smoke_checks.json)。GRPO短测奖励、梯度及首步预热学习率为零，只证明兼容性；正式RL前须用完整SFT分支检查学习信号。后续GRPO命令需携带[私有头文件CPATH](results/agent_feedback/python_headers.json)。仓库中的[训练快照](results/agent_feedback/running_snapshot.json)带采集时间，不是实时状态。

历史故障：前两次短测未完成优化步骤，分别遇到Transformers 5.18预热接口变化和CUDA设备不可用；接口修复保持3%预热。此前GPU重置返回`No devices were found`，并记录GSP固件初始化失败，后经上述整机重启恢复。这些属于运行环境故障，不是方法效果负结果。历史证据见[管理员重置尝试](results/agent_feedback/gpu_reset_attempt.json)和[故障期GPU状态](results/agent_feedback/gpu_readiness.json)，模型来源见[权重校验记录](results/agent_feedback/weights_verified.json)。

## 目录

```text
docs/                 当前方向、状态、计划；archive/ 为旧路线资料
ca_agraphrag/          既有RL环境与策略原型，暂不作为新实验主入口
agent/                旧类型化组合执行器、分析Agent与演示
pipeline/v3/          知识构建、手册处理与v3图文检索
qa_*.py               旧固定策略问答与RoG风格基线
graphrag_retriever.py  共用混合检索
experiments/ results/  历史实验代码和结果
  condition_consistency/ 已结束的BART公开基准实验与结果
  agent_feedback/       新3B工具Agent受控实验入口与记录
evaluation/ datasets/  旧评测集与公开集适配代码
paper/ thesis/         历史论文和旧版毕设稿
reports/               汇报生成脚本
scripts/ tests/        审计、清理、发布检查与离线测试
artifacts/             数据SHA-256清单与清理记录
archive/               已废弃OntoCom等历史代码
```

为保持运行路径，本次未大规模移动代码。原始手册、全文语料、图谱、训练数据和下载基准数据保留原位置，但不随公开代码仓库发布。

## 验证与使用

离线边界测试只需Python 3.10+标准库，不需数据、GPU或API：

```bash
python3 -B -m unittest discover -s tests -v
python3 -B scripts/check_public_tree.py
```

按[产物政策](docs/ARTIFACT_POLICY.md)恢复本地数据后：

```bash
python3 -B scripts/audit_workspace.py --verify
python3 -B -m ca_agraphrag.test_env_oracle
python3 -B -m ca_agraphrag.eval_policy --split dev --policy oracle
```

`--verify`核对清单内全部本地文件；只恢复训练所需子集会报告其他文件缺失。
不带参数运行`audit_workspace.py`可只检查当前训练所需图谱和题集。
只有确认建立新数据版本后才用`--write`更新清单，不能用它掩盖意外变化。

历史`requirements.txt`不是锁定并完整验证过的环境。需要API的旧脚本从环境变量取密钥，参见[.env.example](.env.example)。旧SFT/RL原型恢复训练前需通过[训练就绪门槛](docs/TRAINING_READINESS.md)；新公开实验按[执行计划](docs/ROADMAP.md)建立环境与基线。

## 发布与历史

公开仓库包含源码、文档、历史结果和数据清单，**不提供完整研究数据下载**。
本轮清理947,099,791字节（约903.2 MiB）可重建PDF渲染产物，原始输入保留，见[清理清单](artifacts/cleanup_manifest.json)。
旧Git历史含凭据和大型原始资料，留在本地历史分支；公开`main`从干净根提交开始。不要整体推送旧分支或标签。
