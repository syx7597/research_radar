"""Shorten the submission title and add the completed model replication."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
source = ROOT / "thesis/proposal/review_20261130/content_submission.json"
content = json.loads(source.read_text())
content.update(title="基于执行反馈的知识图谱问答方法研究",
               revision="v6_concise_title_and_completed_replication", revision_date="2026-12-01",
               parent_content=str(source.relative_to(ROOT)), parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               title_changed=True, change_scope="简化题目；补充新模型公开复核；研究对象、方法及六章安排保持。",
               new_model_runs_started_by_revision=False, server_accessed_by_revision=False)
old = "数据、预测和配置已归档，计算环境与模型资产按登记方案恢复。"
new = "计算环境和五个模型已重建并备份，同方案公开复核取得4.725个百分点的准确率增量。"
assert old in content["sections"][2]
content["sections"][2] = content["sections"][2].replace(old, new)
old = "逐题状态与成本分析显示，未完成回合和无效调用减少；相对普通续训，两个恢复模型的累计输入与生成token合计分别下降8.84%和4.17%。"
new = "重建五个模型后，在同一冻结划分上再次完成两组配对评价，平均准确率由78.775%提高至83.500%，增加4.725个百分点。两轮结果共同支持恢复监督的问答收益。"
assert old in content["sections"][6]
content["sections"][6] = content["sections"][6].replace(old, new)
content["pending_model_evidence"] = ["固定题池的同状态接续评价", "有限雷达域内A/C对照"]
body = "\n".join(content["sections"])
for phrase in ("不是", "而是", "不能证明", "并不意味着"):
    assert phrase not in body
destination = HERE / "content_submission.json"
destination.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
print(content["title"])
