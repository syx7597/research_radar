"""Align the existing proposal with two method contributions; preserve v7 layout."""
import hashlib
import json
import re
import zipfile
from pathlib import Path
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PARENT = ROOT / "thesis/proposal/review_20261212"
original = json.loads((PARENT / "content_submission.json").read_text())
content = json.loads(json.dumps(original))
lines = [s.splitlines() for s in content["sections"]]

lines[0][2] = "成功轨迹提供完整求解示范，失败历史提供实际偏离状态。本课题通过结果依赖映射和执行重放构造可靠的恢复监督，训练小模型继续求解；对于保留多步操作的历史，进一步复用已经完成的分支，减少补齐参考目标所需的操作。"
lines[1][1] = "研究依赖一致的恢复监督与多步历史中的依赖图复用，提高小模型继续求解的能力和离线恢复目标的构造效率。以公开任务验证方法效果，以雷达资料开展有限应用和适用条件分析。"
lines[1][4] = "（2）多步恢复目标构造。将参考程序和已有结果表示为有序依赖表达式，识别并复用满足条件的已完成分支，补齐缺失节点，研究固定表达式约束下的追加调用数及目标长度。"
lines[1][5] = "（3）公开验证与有限应用。比较普通、真实分歧和重复动作训练，分析完整问答与相同状态下的接续行为；以雷达参数查询研究知识表示、执行适配及来源约束。"
lines[1][7] = "首先，将真实历史中的结果依赖与参考求解步骤可靠衔接。其次，在多步历史中识别可以继续利用的分支，生成更短且可核验的恢复目标。最后，通过匹配训练条件和执行起点的对照，分别评价模型学习效果与目标构造效率。"
lines[2][1] = "技术路线围绕实际执行历史展开：单次分歧经依赖映射形成恢复监督，开展配对训练与问答评价；多步历史经依赖图复用补齐参考目标，开展离线效率验证。两部分共享固定知识库、只读确定性查询和可引用的中间结果，专业资料案例用于分析应用条件。"
lines[2][3] = "将参考依赖映射到当前结果，保持操作与字面参数语义，逐步重放并核验最终答案。多步构造按函数、参数和有序依赖建立表达式索引，校验可用结果后复用已有节点，再按拓扑顺序执行缺失步骤。模型正式问答依据题目和工具反馈自主生成动作。"
lines[2][7] = "（2）同状态恢复与重复动作对照。第一批2400题池筛得357道失败题，四模型完成2856次接续。第二批独立2000题池筛得280题，新增重复上一步的E训练组，C/E监督目标相同，六模型完成3360次接续。以相同偏离历史下C−E为主要比较，另报正常历史和原留出集完整问答补测。"
lines[2][8] = "（3）构造效率。414对历史检查原编号与依赖映射的执行一致性；多步历史比较从头重做、共同前缀、按序找回和依赖图复用。主位置额外保留四次调用，371题上统计追加调用和监督token，并在六个检查点的失败历史中复核。该项评价离线目标构造。"
lines[2][12] = "两项方法均已有实现和可核验结果。公开完整问答、两批同状态评价和重复动作对照支持恢复训练效果；多步构造与跨历史来源复核支持目标长度的改善。专业资料开发和受控接续完成应用诊断，后续集中于来源核查、导师审阅和论文定稿。"
lines[3] = [
    "（1）依赖一致的执行恢复监督方法。保留模型真实分歧及反馈，通过结果映射与执行重放生成可靠后缀，仅监督后续动作，形成适应偏离状态的小模型训练方案。普通续训和重复动作对照共同检验真实历史的训练价值。",
    "（2）面向多步历史的依赖图复用构造方法。以有序表达式和执行结果一致性识别已完成分支，按拓扑关系补齐缺失节点，在固定参考表达式约束下分析追加调用下界，并通过离线实验检验构造效率。",
    "公开问答、状态接续及构造实验分别支撑上述两项方法。雷达资料承担专业参数查询的任务适配与应用分析，结果围绕模型实际完成情况、条件和来源保持展开。",
]
lines[4][2] = "第三章 依赖一致恢复监督方法。说明真实分歧监督构造、配对训练，以及多步历史中的依赖图复用算法。"
lines[4][3] = "第四章 公开实验与恢复行为分析。报告A/C/E问答与同状态对照、多步目标构造、结构分层及成本。"
lines[5][3] = "第2个月：公开问答、重训复现、两批同状态评价与重复动作对照，已完成。"
lines[5][4] = "第3个月：多步依赖图构造、六模型历史复核及有限专业资料开发评价，已完成；结果已纳入论文。"
lines[5][9] = "完成以执行恢复为主线的硕士学位论文；形成恢复监督训练和依赖图复用构造两项方法的代码、实验与分析材料；形成有限专业资料应用研究及可追溯案例，完善相关方法论文稿。"
lines[6][0] = "恢复监督已形成418个普通／恢复配对；414对可比历史中，全部后缀调用可执行数由65提高至414。多步构造在371题上将按序找回的2017次追加调用降至1762次，减少12.64%；六模型历史复核的降幅为11.91%至14.22%。"
lines[6][1] = "KQA Pro项目留出2000题的历史实验平均提升4.75个百分点；固定语料重训后，A与C的平均准确率为78.775%和83.500%。E组完整问答补测为79.350%，C−E为4.150个百分点。两种子共享该轮初始模型，区间按题配对计算。"
lines[6][2] = "第一批357题条件评价中，C−A的偏离增量比正常增量高20.59个百分点。第二批280题中，偏离接续A、E、C的平均准确率为6.61%、9.46%、39.46%；主要比较C−E为30.00个百分点，95%区间[24.64,35.36]。两批状态及完整问答分别报告。"
content["sections"] = ["\n".join(s) for s in lines]
content.update(revision="v8_two_method_contributions", revision_date="2026-12-29",
               parent_content=str((PARENT / "content_submission.json").relative_to(ROOT)),
               parent_sha256=hashlib.sha256((PARENT / "content_submission.json").read_bytes()).hexdigest(),
               change_scope="统一两项方法贡献，补充E对照与多步构造结果，保持有限雷达应用。",
               pending_model_evidence=[], title_changed=False)
body = "\n".join(content["sections"])
assert not any(x in body for x in ["不是", "而是", "不能证明", "并不意味着"])
(HERE / "content_submission.json").write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")

# Scoped OOXML patch: keep every package part except document.xml byte-identical.
reference = PARENT / "华东师范大学研究生学位论文开题报告登记表_题目与主线同步稿_v7.docx"
output = HERE / "华东师范大学研究生学位论文开题报告登记表_两项方法主线稿_v8.docx"
ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
strip = lambda s: re.sub(r"^#{2,3}\s+", "", s)
with zipfile.ZipFile(reference) as src:
    root = etree.fromstring(src.read("word/document.xml"))
    paragraphs = root.xpath(".//w:p", namespaces=ns)
    changed = 0
    for before, after in zip(original["sections"], content["sections"]):
        assert len(before.splitlines()) == len(after.splitlines())
        for a,b in zip(before.splitlines(), after.splitlines()):
            a,b = strip(a),strip(b)
            if a == b: continue
            matches=[p for p in paragraphs if "".join(p.xpath(".//w:t/text()", namespaces=ns)) == a]
            assert len(matches)==1, a[:40]
            ts=matches[0].xpath(".//w:t", namespaces=ns)
            assert len(ts)==1, "Expected one existing formatted text run"
            ts[0].text=b
            changed += 1
    xml=etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
    with zipfile.ZipFile(output,"w") as dst:
        for info in src.infolist():dst.writestr(info,xml if info.filename=="word/document.xml" else src.read(info.filename))
with zipfile.ZipFile(reference) as a,zipfile.ZipFile(output) as b:
    assert a.namelist()==b.namelist()
    preserved=[n for n in a.namelist() if n!="word/document.xml"]
    assert all(a.read(n)==b.read(n) for n in preserved)
    old,new=etree.fromstring(a.read("word/document.xml")),etree.fromstring(b.read("word/document.xml"))
    for t in old.xpath(".//w:t",namespaces=ns):t.text=""
    for t in new.xpath(".//w:t",namespaces=ns):t.text=""
    assert etree.tostring(old)==etree.tostring(new), "Formatting or structural change"
record={"date":"2026-12-29","title":content["title"],"reference":str(reference.relative_to(ROOT)),
        "reference_sha256":hashlib.sha256(reference.read_bytes()).hexdigest(),
        "output":str(output.relative_to(ROOT)),"output_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
        "content_sha256":hashlib.sha256((HERE/'content_submission.json').read_bytes()).hexdigest(),
        "paragraphs_changed":changed,"preserved_package_parts":preserved,"structure_and_formatting_preserved":True,
        "personal_fields_unchanged":True,"signature_area_unchanged":True,
        "chinese_characters":len(re.findall(r"[\u4e00-\u9fff]",body))}
(HERE/'build_record.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:record[k] for k in ['paragraphs_changed','chinese_characters','structure_and_formatting_preserved']},ensure_ascii=False))
