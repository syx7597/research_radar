"""Export verified aggregate V3 results without rescoring or modifying the thesis.

Pending inputs produce a JSON status only. Completed inputs are hash-checked;
scored private rows are hashed, never parsed. No model, gold or prediction rows
are loaded, and no existing export directory is overwritten.
"""
from __future__ import annotations

import csv
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path("results/agent_feedback/rebuild_20261130_v2/same_state_final_20261202_v3")
COHORT = ROOT.parent / "same_state_recheck_v1/cohort.json"
SCRIPT = Path("scripts/same_state_final_20261202/export_report.py")
CODE = {"verifier_sha256": "scripts/same_state_final_20261202/verify_results.py",
        "assembly_helper_sha256": "scripts/same_state_completion_20261201/verify_results.py",
        "statistic_helper_sha256": "scripts/same_state_recheck_20261201/verify_results.py"}
ARMS = ("A_20261003", "C_20261003", "A_20261004", "C_20261004")
LABELS = dict(zip(ARMS, ("A1", "C1", "A2", "C2")))
CONDITIONS = {"clean": "N", "divergent": "D"}
COSTS = ("continuation_calls", "invalid_calls", "input_tokens", "generated_tokens", "total_tokens")
CONTRASTS = ("divergent_C_minus_A", "clean_C_minus_A", "difference_of_differences")
N = 357
FLOW_LABELS = {"fixed_pool":"固定候选题池", "free_run_answer_correct":"I自由回答匹配参考答案",
    "no_shared_successful_prefix":"无共同成功前缀", "accepted":"通过构造和预算准入",
    "reference_execution_failed":"参考程序执行失败", "divergence_terminated_episode":"偏离动作已终止回合",
    "reference_answer_mismatch":"参考程序答案不匹配", "reference_token_budget":"参考后缀超出预算",
    "replay_accepted_pairs":"可重放构造对", "eligible_pairs":"最终合格状态对",
    "states_per_arm":"每臂状态", "retained_four_arm_rows":"四臂保留结果"}


def safe(path):
    path = Path(path)
    if path.is_absolute() or ".." in path.parts or not path.resolve().is_relative_to(PROJECT.resolve()):
        raise ValueError("Project-relative export source required")
    current = Path(".")
    for part in path.parts:
        current = current / part
        if current.is_symlink(): raise ValueError("Export sources and destinations must not be symlinks")
    return path


def sha(path):
    digest = hashlib.sha256()
    with safe(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""): digest.update(block)
    return digest.hexdigest()


def read(path): return json.loads(safe(path).read_text())


def verify(path, expected, checked):
    path = safe(path)
    if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected) or sha(path) != expected:
        raise ValueError("Completed source SHA differs: " + str(path))
    checked[str(path)] = expected


def finite(value): return type(value) in (int, float) and math.isfinite(value)


def load_verified():
    if Path.cwd().resolve() != PROJECT.resolve(): raise ValueError("Run the exporter from the project root")
    needed = [ROOT / "analysis.complete.json", ROOT / "parent_result_review.json"]
    missing = [str(p) for p in needed if not safe(p).is_file()]
    if missing: return None, {"status": "pending", "missing": missing, "outputs_created": False}
    complete, review = map(read, needed)
    if review.get("status") != "passed":
        return None, {"status": "pending", "reason": "independent_review_not_passed", "review_status": review.get("status"), "outputs_created": False}
    if (review.get("schema") != "same_state_final_result_review_v3" or review.get("evidence_kind") != "real_model"
            or review.get("independent_recompute") is not True or complete.get("evidence_kind") != "real_model"
            or review.get("questions") != N or review.get("assembled_rows") != 8*N):
        raise ValueError("Complete production V3 independent review required")
    checked = {}
    verify(needed[0], review["analysis_complete_sha256"], checked)
    plan_path, summary_path = ROOT / "plan.json", ROOT / "analysis/summary.json"
    private_path, manifest_path = ROOT / "analysis/question_results.private.jsonl", ROOT / "assembly_manifest.json"
    verify(plan_path, review["plan_sha256"], checked)
    verify(summary_path, review["summary_sha256"], checked)
    # Opaque integrity check only; correctness rows are never parsed here.
    verify(private_path, review["question_results_sha256"], checked)
    if (complete.get("plan_sha256") != checked[str(plan_path)]
            or complete.get("outputs_sha256") != {str(summary_path): checked[str(summary_path)], str(private_path): checked[str(private_path)]}):
        raise ValueError("Complete analysis output inventory differs")
    plan, summary = read(plan_path), read(summary_path)
    if plan.get("schema") != "same_state_final_plan_v3" or plan.get("ready") is not True or plan.get("evidence_kind") != "real_model":
        raise ValueError("Final production plan differs")
    if plan.get("source_cohort", {}).get("path") != str(COHORT): raise ValueError("Original fixed cohort required")
    verify(COHORT, plan["source_cohort"]["sha256"], checked)
    verify(manifest_path, complete["assembly_manifest_sha256"], checked)
    manifest = read(manifest_path)
    if manifest.get("schema") != "same_state_final_assembly_v3" or manifest.get("source_cohort") != plan["source_cohort"]:
        raise ValueError("Assembly refers to a different source cohort")
    for field, path in CODE.items(): verify(path, review[field], checked)
    verify("experiments/agent_feedback/same_state_analysis.py", complete["analysis_sha256"], checked)
    # Check only the aggregate sources actually used by this exporter. The full
    # raw-file/model inventory remains bound by the completed review itself.
    verified = review.get("verified_inputs_sha256", {})
    for path in (plan_path, summary_path, private_path, COHORT, manifest_path):
        if verified.get(str(path)) != checked[str(path)]: raise ValueError("Export source was not part of the passed independent review")
    checked[str(needed[1])] = sha(needed[1]); checked[str(SCRIPT)] = sha(SCRIPT)
    cohort = read(COHORT)
    return {"summary": summary, "cohort": cohort, "complete": complete, "review": review, "inputs_sha256": checked}, None


def metrics(bundle):
    summary, cohort, complete, review = (bundle[k] for k in ("summary", "cohort", "complete", "review"))
    if (summary.get("schema") != "same_state_analysis_v1" or summary.get("questions") != N
            or summary.get("continuation_replay_passed") is not True or set(summary["arms"]) != set(ARMS)
            or summary["bootstrap"].get("replicates") != 5000 or summary["bootstrap"].get("seed") != 20261018
            or summary["bootstrap"].get("unit") != "question" or summary["bootstrap"].get("confidence_level") != .95):
        raise ValueError("Fixed 357-question joint-bootstrap analysis required")
    results, costs = [], []
    for arm in ARMS:
        if set(summary["arms"][arm]) != set(CONDITIONS): raise ValueError("Both original conditions required")
        for condition, label in CONDITIONS.items():
            row = summary["arms"][arm][condition]
            if (row.get("questions") != N or any(type(row.get(k)) is not int for k in ("correct", "finished"))
                    or not 0 <= row["correct"] <= row["finished"] <= N): raise ValueError("Invalid complete arm counts")
            results.append({"arm": arm, "model": LABELS[arm], "condition": label, "questions": N, "correct": row["correct"],
                "accuracy_percent": 100*row["correct"]/N, "finished": row["finished"], "completion_percent": 100*row["finished"]/N})
            for name in COSTS:
                value = row["costs"][name]
                if (type(value.get("total")) is not int or value["total"] < 0
                        or any(not finite(value.get(k)) or value[k] < 0 for k in ("mean", "p95"))
                        or not math.isclose(value["mean"], value["total"]/N, abs_tol=1e-9)):
                    raise ValueError("Cost denominator or recorded counter differs")
                costs.append({"arm": arm, "model": LABELS[arm], "condition": label, "metric": name, "questions": N,
                              "total": value["total"], "mean": value["mean"], "p95": value["p95"]})
            if row["costs"]["total_tokens"]["total"] != row["costs"]["input_tokens"]["total"] + row["costs"]["generated_tokens"]["total"]:
                raise ValueError("Total tokens must equal input plus new generation")
    expected = {c: 100*sum(summary["arms"][f"C_{s}"][c]["correct"]-summary["arms"][f"A_{s}"][c]["correct"]
                           for s in (20261003,20261004))/(2*N) for c in CONDITIONS}
    estimates = (expected["divergent"], expected["clean"], expected["divergent"]-expected["clean"])
    contrasts = []
    if set(summary["contrasts"]) != set(CONTRASTS): raise ValueError("All three pre-registered contrasts required")
    for key, estimate in zip(CONTRASTS, estimates):
        value = summary["contrasts"][key]; interval = value.get("ci95_pp")
        if (not finite(value.get("delta_pp")) or not math.isclose(value["delta_pp"], estimate, abs_tol=1e-9)
                or value.get("questions") != N or not isinstance(interval,list) or len(interval)!=2
                or any(not finite(v) for v in interval) or interval[0]>interval[1]
                or any(abs(v)>(200 if key=="difference_of_differences" else 100)+1e-9 for v in interval)):
            raise ValueError("Contrast or original CI differs")
        if any(not math.isclose(value[field], review["contrasts"][key][field], abs_tol=1e-9) for field in ("delta_pp",)) or interval!=review["contrasts"][key]["ci95_pp"]:
            raise ValueError("Contrast no longer matches the independent recount")
        contrasts.append({"contrast":key,"estimate_pp":value["delta_pp"],"ci95_lower_pp":interval[0],"ci95_upper_pp":interval[1],
                          "questions":N,"bootstrap_replicates":5000,"bootstrap_seed":20261018})
    counts = cohort["counts"]
    if (cohort.get("schema")!="same_state_cohort_v1" or cohort.get("source_questions")!=2400 or cohort.get("eligible_pairs")!=N
            or not N <= cohort.get("replay_accepted_pairs",-1) <= 2400
            or any(type(v) is not int or v<0 for v in counts.values()) or sum(counts.values())!=2400
            or counts.get("accepted")!=N or cohort.get("all_source_questions_accounted_for") is not True
            or cohort.get("all_source_rollouts_replayed") is not True or cohort.get("AC_predictions_used") is not False):
        raise ValueError("Fixed complete cohort flow required")
    flow=[{"stage":"fixed_pool","count":2400,"unit":"questions"},
          *[{"stage":k,"count":v,"unit":"questions"} for k,v in counts.items()],
          {"stage":"replay_accepted_pairs","count":cohort["replay_accepted_pairs"],"unit":"pairs"},
          {"stage":"eligible_pairs","count":N,"unit":"pairs"},
          {"stage":"states_per_arm","count":2*N,"unit":"states"},
          {"stage":"retained_four_arm_rows","count":8*N,"unit":"rows"}]
    fees=[]
    for name,key in (("historical_V1_V2","source_same_state_gpu_seconds"),("additional_V3","additional_gpu_seconds"),("combined","same_state_gpu_seconds")):
        value=complete[key]
        if not finite(value) or value<0 or not math.isclose(value,review[key],abs_tol=.001):raise ValueError("Actual GPU allocation differs from review")
        fees.append({"phase":name,"gpu_seconds":value,"gpu_hours":value/3600})
    if (fees[1]["gpu_seconds"]>5400+1e-6 or not math.isclose(fees[0]["gpu_seconds"]+fees[1]["gpu_seconds"],fees[2]["gpu_seconds"],abs_tol=.001)):
        raise ValueError("Actual extension or combined fee is inconsistent")
    return {"results":results,"costs":costs,"contrasts":contrasts,"cohort_flow":flow,"gpu_costs":fees}


def csv_text(rows):
    stream=io.StringIO(newline="");writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader();writer.writerows(rows);return stream.getvalue()


def tex_escape(value):
    replacements={"\\":r"\textbackslash{}","&":r"\&","%":r"\%","$":r"\$","#":r"\#","_":r"\_","{":r"\{","}":r"\}","~":r"\textasciitilde{}","^":r"\textasciicircum{}"}
    return "".join(replacements.get(c,c) for c in str(value))


def tex_table(caption,label,headers,rows):
    line=lambda row:" & ".join(map(tex_escape,row))+r" \\"+"\n"
    return ("% Generated from passed V3 aggregate sources; requires booktabs.\n"
        "\\begin{table}[htbp]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n"
        f"\\caption{{{tex_escape(caption)}}}\n\\label{{{label}}}\n\\begin{{tabular}}{{{'l'*len(headers)}}}\n"
        "\\toprule\n"+line(headers)+"\\midrule\n"+"".join(line(r) for r in rows)+"\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def render(data):
    results,costs,contrasts,flow,fees=(data[k] for k in ("results","costs","contrasts","cohort_flow","gpu_costs"))
    content={name+".csv":csv_text(rows) for name,rows in data.items()}
    result_rows=[[r["model"],r["condition"],f'{r["correct"]}/{N}',f'{r["accuracy_percent"]:.2f}',f'{r["finished"]}/{N}',f'{r["completion_percent"]:.2f}'] for r in results]
    cost_index={(r["arm"],r["condition"],r["metric"]):r for r in costs}
    cost_rows=[[r["model"],r["condition"],*[f'{cost_index[r["arm"],r["condition"],k]["mean"]:.2f}' for k in COSTS]] for r in results]
    names=("Delta D","Delta N","Delta D - Delta N")
    contrast_rows=[[name,f'{r["estimate_pp"]:.3f}',f'[{r["ci95_lower_pp"]:.3f}, {r["ci95_upper_pp"]:.3f}]'] for name,r in zip(names,contrasts)]
    flow_rows=[[FLOW_LABELS.get(r["stage"],r["stage"]),r["count"],{"questions":"问题","pairs":"状态对","states":"状态","rows":"结果行"}[r["unit"]]] for r in flow]
    fee_labels={"historical_V1_V2":"历史V1/V2实际","additional_V3":"新增V3实际","combined":"累计实际"}
    fee_rows=[[fee_labels[r["phase"]],f'{r["gpu_seconds"]:.3f}',f'{r["gpu_hours"]:.6f}'] for r in fees]
    content["table_results.tex"]=tex_table("四个固定检查点的同状态问答结果","tab:same_state_final_v3_results",
        ["Model","Condition","Correct","Accuracy (%)","Finished","Completion (%)"],result_rows)
    content["table_costs.tex"]=tex_table("每条状态的平均接续成本","tab:same_state_final_v3_costs",
        ["Model","Condition","Calls","Invalid","Input tokens","Generated tokens","Total tokens"],cost_rows)
    content["table_contrasts.tex"]=tex_table("固定状态下的配对差异及95%置信区间（百分点）","tab:same_state_final_v3_contrasts",
        ["Contrast","Estimate (pp)","95% CI (pp)"],contrast_rows)
    content["table_cohort.tex"]=tex_table("固定候选池到同状态评价样本的流程","tab:same_state_final_v3_cohort",["Stage","Count","Unit"],flow_rows)
    content["table_gpu.tex"]=tex_table("同状态评价的历史与新增实际GPU费用","tab:same_state_final_v3_gpu",["Phase","GPU seconds","GPU hours"],fee_rows)
    markdown=lambda headers,rows:"| "+" | ".join(headers)+" |\n| "+" | ".join(["---"]*len(headers))+" |\n"+"".join("| "+" | ".join(map(str,r))+" |\n" for r in rows)
    content["REPORT.md"]=("# 同状态评价最终结果\n\n固定357个问题、每臂714条状态，四臂共2,856条结果；完整执行重放与独立装配／统计复算通过。\n\n"
        "N表示正常状态（clean），D表示偏离状态（divergent）。A1/C1使用续训种子20261003，A2/C2使用20261004。每个模型、每种条件的分母均为357。\n\n"
        "## 问答结果\n\n"+markdown(["模型","条件","正确数/题数","正确率 (%)","完成数/题数","完成率 (%)"],result_rows)+
        "\n完成率统计形成最终prediction的状态比例；正确率使用原固定答案比较器的评分。\n\n## 配对差异\n\n"+
        markdown(["对比","点估计（百分点）","95%区间（百分点）"],contrast_rows)+
        "\nΔD为偏离状态下两个续训种子的C−A平均正确率差，ΔN对应正常状态；差分为ΔD−ΔN。三个区间直接取原分析的联合问题配对bootstrap结果：5,000次，seed=20261018，每次同时保留两种子及两条件，统计单位为357个问题。区间对应本轮四个固定检查点和357个可构造失败问题。两种子共用本轮同一个I和语料。\n\n"
        "## 接续成本\n\n"+markdown(["模型","条件","平均调用","平均无效调用","平均输入token","平均新生成token","平均总token"],cost_rows)+
        "\n调用、无效调用和生成token均对应当前状态之后的接续；输入token累计每次完整历史预填充。token表统计最终保留的接续结果，GPU费用覆盖全部实际作业，包括重叠生成与中断工作。costs.csv同时保留原始总量、均值与P95。\n\n## 样本来源流程\n\n"+
        markdown(["阶段／原因","数量","单位"],flow_rows)+
        "\n固定I完成2,400题采集，依据实际失败、参考后缀可重放性和双方预算规则形成357对状态。未入选原因分别列示；每对状态在四个检查点上完整保留。\n\n## GPU费用\n\n"+
        markdown(["阶段","实际GPU秒","实际GPU小时"],fee_rows)+
        "\n历史V1/V2费用与新增V3费用分别计入合计；V3追加上限为5,400 GPU秒。费用覆盖加载、重叠生成与中断工作，按实际作业秒数除以3,600换算。\n\n"
        "## 导出文件与来源\n\n五个CSV保留未经显示舍入的数值；五个table_*.tex为可单独插入的booktabs表格。REPORT与LaTeX仅做显示舍入。输入与产物SHA见export_manifest.json。原论文、分析文件和历史数表保持原样。\n")
    return content


def export():
    bundle,pending=load_verified()
    if pending:return pending
    output=safe(ROOT / "report_exports")
    if output.exists():raise FileExistsError("Keep existing complete or partial report exports")
    content=render(metrics(bundle))
    with safe(ROOT / "report_exports.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output.mkdir(exist_ok=False)
        outputs={}
        for name,text in content.items():
            path=output/name
            with path.open("x") as stream:stream.write(text)
            outputs[str(path)]=sha(path)
        # Recheck exactly the same sources after writing, before a completion manifest.
        for path,expected in bundle["inputs_sha256"].items():verify(path,expected,{})
        manifest={"schema":"same_state_final_report_exports_v3","status":"completed","evidence_kind":"real_model_aggregate_export",
            "inputs_sha256":bundle["inputs_sha256"],"outputs_sha256":outputs,"exporter_sha256":sha(SCRIPT),
            "source_integrity_scope":"Aggregate inputs and private scored-row bytes checked against completed independent review; full model/trajectory inventory remains bound by the review artifact.",
            "raw_prediction_rows_parsed":False,"reference_answers_opened":False,"private_correctness_rows_parsed":False,
            "bootstrap_recomputed":False,"aggregate_formulas_checked":True,"display_rounding_only":True,"original_analysis_or_thesis_modified":False}
        with (output/"export_manifest.json").open("x") as stream:json.dump(manifest,stream,ensure_ascii=False,indent=2);stream.write("\n")
    return {"status":"exported","directory":str(output),"artifacts":len(outputs)+1,"questions":N,"outputs_created":True}


if __name__=="__main__":print(json.dumps(export(),ensure_ascii=False))
