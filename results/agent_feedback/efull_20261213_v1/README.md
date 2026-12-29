# 重复组完整问答补测

[方案](protocol.json)在同状态主比较完成后、读取 E 完整问答预测之前固定。新增四个 GPU 分片，原批次边界和原留出题序保持。所有 4,000 条模型行为在 Linux 端重放后统一评分。新增部分与旧 A/C 全量问答相接时，另以独立脚本重算所有检查点的题号、正确性、配对增量与成本。原始输出留在本地 data/ace_full_20261213_v1/。

[完整结果](REPORT.md) · [汇总](summary.json) · [终态](complete.json) · [统计脚本与说明](../../../scripts/ace_full_20261213/analysis/README.md) · [多步构造扩展](dag_supplement/SUMMARY.md)

该补充研究不能作为另一批未见测试，六模型接续的预定主比较仍见[原研究](../ace_20261212_v1/exports/REPORT.md)。
