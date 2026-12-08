# I_discovery开发评价固定尾段

日期：2026-12-08。普通账号yxsong已启动双卡接续，GPU0为[70,90)，GPU1为[90,108)。保留旧71条，补齐37条；额外重合global70只做一致性诊断，固定保留旧行。

同一模型、目录提示、执行器、batch1、greedy及逐题24调用/2048生成token预算。每段最多2700 GPU秒，新增合计最多5400秒，计入领域8小时及项目72小时；旧10041.783055领域GPU秒照计。

旧71行已通过双端SHA、995调用重放及token核验，旧任务进程已退出。旧manifest及未落盘的smoke字段保持。新segment.json明确记录切片，不将子集当成完整评价。

两段齐全后自动装配：原JSONL字节和逐行provenance保留；109条来源行（含边界）全部重放核验，再对固定108题统一评分及与目录基线配对比较。边界有差异则明确记录，选择规则保持。结果与自动备份状态分别见status.json、local_mirror_status.json，完整结果为score.json、result_review.json及complete.json。

本地/服务器各28项CPU检查通过。无新训练，最终24+12题保持。

详见[接续协议](../../../docs/RADAR_DISCOVERY_ADAPTATION_20261206.md)。

最终状态（2026-12-09归档）：完整108题评分及独立复核已完成，见final_status.json、score.json、result_review.json。原status.json保留首次CPU判据失败；scoring_recovery.complete.json记录v2修复后的完成证据。合成39/96、真实0/12，本轮不进入A/C，决定见round_decision.json。
