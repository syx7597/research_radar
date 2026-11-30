"""Create the new proposal prose from the user-revised report's research structure."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "thesis/proposal/user_revision_20261123/sync_record.json"
original = json.loads(SOURCE.read_text())

# Keep the ten references from the authoritative user-revised body. The source
# record excludes personal fields; cover data and the original PDF are not read.
reference_text = original["sections"][0].split("参考文献\n", 1)[1]
references = []
for block in re.split(r"\n(?=\[\d+\])", reference_text):
    references.append(" ".join(block.split()))
assert [int(re.match(r"\[(\d+)\]", x).group(1)) for x in references] == list(range(1, 11))

sections = [
"""## 一、研究意义
知识图谱问答通过检索、筛选、比较等操作利用中间结果逐步求解。操作选择或结果引用出现偏差后，模型可能反复执行无效查询或耗尽调用预算。研究偏离历史下的继续求解，有助于提高小模型多步问答的准确率与执行效率。
成功轨迹提供完整求解示范，失败历史提供模型实际遇到的偏离状态。本课题利用训练集参考程序建立中间结果的对应关系，将后续步骤转换为当前历史下可执行的操作，经重放核验形成恢复监督，再通过参数高效微调改善持续求解表现。
公开知识图谱问答承担主要方法实验。专业资料中的型号、部件、工况和量值约束提供应用任务。本课题选用来源可追溯的雷达资料，通过参数筛选、条件比较和组合查询，考察同一恢复方法的应用表现和适用条件。
## 二、国内外研究现状
程序式知识图谱问答通过可执行操作表达求解过程。KQA Pro为自然语言问题提供KoPL程序和SPARQL查询，覆盖关系遍历、集合运算及限定条件等任务，为恢复目标构造和执行核验提供了基础[1]。Qwen2.5与LoRA等研究使有限计算资源下的小模型训练成为可行路径[2-3]。
多步执行学习关注模型如何利用动作历史与工具观察决定后续步骤。ReAct组织推理与工具调用[4]；DAgger聚合策略实际访问的状态及专家动作[5]。Agent-R通过搜索和轨迹修订构造纠错示范[6]；STeP加入反思与纠正步骤，并对学习位置进行选择[7]；OEC由专家接续学生历史[8]；ReTerm从失败状态收集恢复轨迹并训练模型[9]。这些工作为利用实际执行历史开展恢复学习提供了研究基础。
本课题进一步关注参考程序与实际中间结果之间的依赖对应，通过结果映射和执行重放构造可核验的后续监督。专业资料应用同时需要保持答案与依据的联系，ALCE对答案质量及引用质量分别评价[10]，为本课题的来源支持评价提供参考。
## 参考文献
""" + "\n".join(references),
"""## 一、研究目标
研究基于执行反馈的依赖一致恢复监督方法，提高小模型在多步知识图谱查询中偏离执行历史后的继续求解能力。以公开任务评价问答效果、恢复行为和调用成本，并通过专业资料案例考察任务适配与应用表现。
## 二、研究内容
（1）恢复监督构造与训练。采集训练题的真实失败历史，保留共同成功前缀及首次参考分歧，建立参考结果与实际结果的对应关系，核验后续操作，构造普通／恢复配对材料并进行LoRA续训。
（2）公开实验与恢复行为分析。比较两类训练方案的完整问答效果，在相同正常历史和偏离历史下评价继续求解，结合构造诊断、状态转移与成本说明方法的作用。
（3）专业资料任务适配。以雷达资料为案例，将带有主体、部件、条件及出处的参数记录接入可执行查询，开展同一恢复方案的域内对照，分析完整答案及典型执行过程。
## 三、拟解决的关键问题
首先，额外操作可能使实际结果编号与参考程序不同，需要保持后续步骤对正确结果的引用。其次，恢复样本需要同时保留实际历史和可靠的学习目标。最后，需要通过匹配训练条件与执行状态的对照，分析恢复监督带来的效果，并考察其在条件参数查询中的适用性。""",
"""## 一、研究方法与技术路线
课题按照恢复监督构造、配对训练、公开效果与同状态分析、专业资料应用的顺序推进。查询在固定知识库上只读、确定性地执行，中间结果以可引用编号保存。参考程序用于训练目标构造与离线核验；正式问答由模型根据问题和实际反馈自主生成操作。
先记录初始模型在训练题上的自由执行，从未完成或答错的回合提取共同成功前缀及首次参考分歧动作与观察。完整回合结果判定任务失败，参考分歧确定恢复构造位置。
将参考结果编号映射到当前实际结果，保持操作及字面参数的语义，使后续步骤引用共同前缀或新执行后缀的对应结果。通过重放检查输入类型、参考观察和最终答案，形成可执行恢复目标。
采用Qwen2.5-3B-Instruct与LoRA。普通组A与恢复组C共享初始模型、成功材料、逻辑后缀和题目顺序，匹配监督token。配对部分仅监督后续助手动作，已有历史、分歧和工具观察作为输入。
雷达记录与查询接口保留主体、参数、条件和来源关联，支持筛选、连接与数值比较；执行结果直接形成含参数、条件及出处的答案。
## 二、实验方案
（1）公开问答对照。沿用KQA Pro的5000题训练、500题开发和2000题项目留出划分。仅从训练题构造恢复样本，主要比较A/C的准确率、任务完成率、调用次数及token成本。两个续训随机种子共享初始模型和语料；一次性程序生成P作为执行形式与成本参照。配对统计同时报告改正、退步及题目抽样区间。
（2）相同执行状态评价。由同一初始模型在固定2400题候选池中采集并冻结合格历史，每题保留正常历史与加入实际分歧后的历史。两类训练模型从相同历史继续执行，并使用相同剩余调用和生成预算。分别比较偏离历史和正常历史下的接续准确率、完成情况与成本，分析恢复行为。
（3）恢复目标构造检查。在保存的历史配对上比较直接沿用参考编号和进行结果映射两种方式，检查后缀调用、参考观察及答案的一致性，解释依赖对应对训练目标有效性的影响。
（4）专业资料应用对照。沿用冻结的576条训练题、108条开发题，以及四个新来源的24道基础题和12道组合题。训练领域初始模型，采集训练题失败并配对续训；固定知识记录与接口，分表报告基础题、组合题及逐来源结果，分析答案、条件保持、任务完成和出处支持。
最终36道领域评价题拟在模型评分前逐题对照原文进行真人核查，固定参考答案与争议处理规则，保留交叉复核记录。既有AI审阅按实际身份单独归档。资料整理细节与扩展清单保存在附录和研究材料中，应用正文集中于任务衔接、方法对照及案例分析。
## 三、可行性分析
恢复监督构造、LoRA训练及配对评价已有完整实现，公开2000题留出实验取得平均4.75个百分点的准确率增量。数据、预测和配置已归档，计算环境与模型资产按登记方案恢复。专业资料的冻结题目、参考程序和接口已准备，后续重点为同状态实测及一轮有限域内对照。""",
"""（1）依赖一致的恢复监督方法。将模型实际产生的偏离历史与训练集参考程序结合，通过结果映射和执行重放构造后续监督，再进行小模型参数训练，形成面向多步执行恢复的方法。
（2）受控实验与恢复行为研究。匹配初始化、成功材料和监督量，结合完整问答与相同历史下的接续评价，从答案、执行行为和成本三个层面检验训练方案。
（3）专业资料应用价值。将同一恢复方法适配到带有型号、部件、工况和量值约束的雷达资料查询，结合来源可追溯的任务与案例分析，为小模型技术资料问答提供应用依据。""",
"""第一章 绪论。介绍多步执行偏离问题、研究意义、目标与技术路线。
第二章 相关工作与任务定义。介绍程序式知识图谱问答、小模型训练和恢复学习，定义执行状态与评价对象。
第三章 依赖一致恢复监督方法。说明失败历史选择、结果映射、后缀核验和配对训练。
第四章 公开实验与恢复行为分析。报告受控问答效果，分析同状态接续、构造机制、状态转移及成本。
第五章 专业技术资料问答应用研究。以雷达资料为案例，说明任务适配，开展同一方法的域内对照和典型案例分析。
第六章 总结与展望。总结方法成果、执行表现、应用发现及后续研究。
附录与研究材料。保存领域资料整理、接口实现及扩展核查清单。""",
"""## 一、研究进度
沿用既定六个月阶段安排，结合已完成工作与提交节点推进。
第1个月：完善研究方案和文献综述，整理既有数据与证据，核验训练环境、模型身份和数据划分，落实来源核查规则。
第2个月：优先完成公开同状态评价，整合配对问答效果、恢复行为、构造诊断和成本分析。
第3个月：开展有限的领域初始训练、失败采集和A/C续训，利用开发任务分析表现并确定复现安排。
第4个月：完成固定基础题与组合题的真人来源核查和模型评价，整理应用案例及适用条件。
第5个月：完善六章论文主体、实验图表与参考文献，依据导师意见修订。
第6个月：完成论文定稿、研究材料归档和答辩准备。
## 二、预期成果
完成以多步执行恢复为主线的硕士学位论文；形成恢复监督构造、参数高效训练及配对评价代码和记录；形成公开任务的效果与行为分析报告，以及有限专业资料应用评价和可追溯案例，并完善相关学术论文稿。""",
"""前期已完成知识图谱问答与恢复学习相关文献整理，实现恢复监督构造及LoRA训练流程，形成418个历史准入配对，并完成普通续训与恢复续训的公开任务对照。
在KQA Pro的2000题项目留出集上，两个共享初始模型与语料的续训种子，平均准确率由78.75%提高至83.50%，增加4.75个百分点。逐题状态与成本分析显示，未完成回合和无效调用减少；相对普通续训，两个恢复模型的累计输入与生成token合计分别下降8.84%和4.17%。
在414个严格可比的构造样例中，直接沿用编号有65条后缀全部调用可执行，结果映射后414条通过参考核验，形成了监督目标构造的机制证据。模型预测、评分、配置和构造记录已归档。
专业资料部分已形成可追溯的雷达参数记录与查询接口。既有96题条件表示对照中，正文正确数由73提高至80；该项结果为应用知识组织提供了依据。新一轮576/108/24+12题目及参考程序已冻结并通过CPU执行检查，AI来源审阅已完成，真人核查列入后续计划。
已形成六章学位论文工作稿和中英文方法论文稿。下一阶段优先完成同状态模型评价，再开展有限域内A/C对照，将实际结果补入行为分析和应用章节。""",
]

content = {
    "title": "基于执行反馈的小模型多步知识图谱问答方法研究",
    "sections": sections,
    "personal_fields": "leave blank in the original unfilled form; no personal information copied",
    "schedule": "existing six-month stage plan; no reset of submission deadline",
    "revision": "multistep_execution_recovery_mainline_20261130",
    "revision_date": "2026-11-30",
    "target_pages": 8,
    "parent_content": "thesis/proposal/user_revision_20261123/sync_record.json",
    "parent_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "structure_reference": "thesis/proposal/review_20261121/content_submission.json",
    "change_scope": "Method and public-evidence mainline; domain removed from title; bounded radar application links the same recovery method to conditional technical-document tasks; implementation inventories moved to appendices/materials.",
    "title_changed": True,
    "new_model_runs_started_by_revision": 0,
    "server_accessed_by_revision": False,
    "pending_model_evidence": ["same-state continuation evaluation", "new radar-domain paired A/C training and evaluation"],
    "reference_handling": "Ten reference entries preserved from the user-revised body; extraction line breaks normalized to spaces.",
}

body = "\n".join(sections)
assert len(sections) == 7
assert not re.search(r"不能|不代表|不构成|不声称|不冒充|不等于|审辩|不是|而是", body)
assert not re.search(r"普适性证明|证明普适|跨领域泛化已", body)
path = HERE / "content_submission.json"
path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
report = {
    "schema": "proposal_mainline_text_review_v1",
    "date": "2026-11-30",
    "source": content["parent_content"],
    "source_sha256": content["parent_sha256"],
    "content_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "title": content["title"],
    "sections": len(sections),
    "references": len(references),
    "chinese_characters": len(re.findall(r"[\u4e00-\u9fff]", body)),
    "chinese_characters_by_section": [len(re.findall(r"[\u4e00-\u9fff]", x)) for x in sections],
    "personal_fields_read": False,
    "original_user_pdf_modified": False,
    "user_modified_v4_docx_modified": False,
    "method_is_training_data_construction_plus_lora": True,
    "reference_program_training_and_offline_role_explicit": True,
    "public_results_and_pending_domain_results_separated": True,
    "human_and_ai_review_separated": True,
    "domain_human_review_target": "new 24 basic + 12 compositional questions before model scoring",
    "new_research_branches_added": [],
    "forbidden_defensive_or_contrast_markers": 0,
    "page_count_verified": False,
    "layout_note": "Use existing seven-section form builder; aim 7–8 pages and visually inspect after export.",
}
(HERE / "text_review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))
