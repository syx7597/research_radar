"""Source-only semantic admission for one bounded KoPL recovery diagnostic.

This script reads the original 96 questions, 502 readings and pre-model rubric
clarifications. It never reads model outputs or the later 24+12 final task set.
Manual semantic decisions below are made before the new mechanism evaluation.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

from experiments.agent_feedback.environment import Episode
from experiments.condition_consistency.executor import KoPLExecutor, validate_program
from .kopl_record_bridge import build_graph, compact, load_snapshot, reading_id

SELF = Path("experiments/radar_domain/mechanism_eligibility_20261209.py")
QUESTIONS = Path("artifacts/thesis_direction_review/radar_questions_v1/selection.json")
PRIVATE = Path("data/radar_domain_mechanism_20261209/eligibility_review.json")
PUBLIC = Path("results/radar_domain/mechanism_20261209/eligibility_review_summary.json")
TYPES = {"simple_attribute", "quantity_form", "qualified_attribute"}
RUBRICS = [Path("data/radar_sources_v2/qa_v1") / name for name in
    ("scoring_adjudication.json", "author_rubric_response.json", "review_rubric_closure_second.json")]

# A target identifies an offline source witness, never a model-visible selector.
TARGETS = {
    "RQ2-WRS-01": "WX-0054", "RQ2-WRS-02": "WX-0014", "RQ2-WRS-03": "WX-0010",
    "RQ2-WRS-04": "WX-0011", "RQ2-WRS-05": "WX-0045", "RQ2-WRS-07": "WX-0020",
    "RQ2-RNG-01": "WX-0105", "RQ2-RNG-02": "WX-0112", "RQ2-RNG-03": "WX-0071",
    "RQ2-RNG-04": "WX-0099", "RQ2-RNG-05": "WX-0098", "RQ2-RNG-06": "WX-0117",
    "RQ2-RNG-07": "WX-0106",
    "RQ2-GMW-01": "WX-0140", "RQ2-GMW-02": "WX-0171", "RQ2-GMW-03": "WX-0139",
    "RQ2-GMW-04": "WX-0141", "RQ2-GMW-05": "WX-0179",
    "RQ2-MRR-01": "MRR-0037", "RQ2-MRR-02": "MRR-0026", "RQ2-MRR-03": "MRR-0045",
    "RQ2-MRR-05": "MRR-0051",
    "RQ2-FUR-01": "marine-0001", "RQ2-FUR-02": "marine-0044", "RQ2-FUR-03": "marine-0043",
    "RQ2-FUR-04": "marine-0037", "RQ2-FUR-05": "marine-0018",
    "RQ2-JRC-01": "marine-0100", "RQ2-JRC-02": "marine-0114", "RQ2-JRC-03": "marine-0095",
    "RQ2-JRC-04": "marine-0055", "RQ2-JRC-05": "marine-0112", "RQ2-JRC-06": "marine-0098",
    "RQ2-JRC-07": "marine-0130",
    "RQ2-GAR-01": "marine-0164", "RQ2-GAR-02": "marine-0147", "RQ2-GAR-03": "marine-0148",
    "RQ2-GAR-04": "marine-0139", "RQ2-GAR-05": "marine-0138", "RQ2-GAR-08": "marine-0162",
    "RQ2-RAY-01": "RAY-0095", "RQ2-RAY-02": "RAY-0004", "RQ2-RAY-03": "RAY-0097",
    "RQ2-RAY-05": "RAY-0096", "RQ2-RAY-06": "RAY-0042",
}
SUBJECTS = {"RQ2-RNG-03": "RANGER-X1", "RQ2-RNG-04": "RANGER-X5", "RQ2-RNG-05": "RANGER-X1",
    "RQ2-RNG-06": "RANGER-X5", "RQ2-RNG-07": "RANGER-X5", "RQ2-MRR-01": "MRR-PRO",
    "RQ2-MRR-02": "MRR-2", "RQ2-MRR-03": "MRR-PRO", "RQ2-MRR-05": "MRR-PRO",
    "RQ2-RAY-03": "Cyclone", "RQ2-RAY-06": "Cyclone"}
CONDITIONS = {
    "RQ2-WRS-03": [("quantity_role", "peak power")],
    "RQ2-WRS-07": [("configuration", "with waveguide filters")],
    "RQ2-RNG-06": [("antenna_diameter", "1.0m")],
    "RQ2-RNG-07": [("quantity_role", "typical minimum discernible signal")],
    "RQ2-GMW-04": [("configuration", "configurable")],
    "RQ2-GMW-05": [("quantity_role", "average")],
    "RQ2-MRR-03": [("adjustability", "adjustable")],
    "RQ2-JRC-07": [("required condition", "AC power")],
    "RQ2-GAR-05": [("state", "operating")],
    "RQ2-GAR-08": [("plane", "horizontal"), ("angular region", "outside ±10 degrees of main")],
    "RQ2-RAY-03": [("selection", "User Selectable")],
}
EXCLUDED = {
    "RQ2-WRS-06": ("multiple_requested_fields", "题面同时要求动态范围及脉宽、NEBW条件；value_text只含动态范围。"),
    "RQ2-GMW-06": ("multiple_requested_fields", "题面同时要求灵敏度及脉宽条件；单个value_text不含该条件。"),
    "RQ2-GMW-07": ("multiple_requested_fields", "题面要求区分常规与可选校准，分别由两条读法表达。"),
    "RQ2-GMW-08": ("multiple_requested_fields", "题面同时要求旁瓣值与角度适用范围。"),
    "RQ2-MRR-04": ("conservative_duplicate_identity_scope", "相同平均间隔由MRR-0004与MRR-0021两条读法表达；原题引用后者，前者另有可调标记。本轮不新增跨引用消歧规则，也不静默取首项。"),
    "RQ2-MRR-06": ("multiple_requested_fields", "题面明确要求反射率与z、Δz、Δt三个测量条件，原评分澄清保留全部要求。"),
    "RQ2-MRR-07": ("multiple_requested_fields", "题面同时要求加热器电压选项及最大功率，涉及不同属性读法。"),
    "RQ2-MRR-08": ("multiple_requested_fields", "题面同时要求占空比数值及定义；value_text只含数值界限。"),
    "RQ2-FUR-06": ("multiple_requested_fields", "题面同时要求湿度上限与适用温度。"),
    "RQ2-FUR-07": ("multiple_requested_fields", "题面同时要求目标数量与距离范围，单值不覆盖两字段。"),
    "RQ2-GAR-06": ("multiple_requested_fields", "题目索取三个工作设置；rotation speed的value_text只给48 rpm。"),
    "RQ2-GAR-07": ("multiple_requested_fields", "题面同时要求湿度规格与温度条件。"),
    "RQ2-RAY-04": ("multiple_variant_readings_without_selector", "三种天线尺寸各有同值转速读法，题面未指定尺寸；本轮要求单一读法且不静默取首项。"),
    "RQ2-RAY-07": ("multiple_requested_fields", "题面同时要求湿度上限及对应温度。"),
    "RQ2-RAY-08": ("multiple_requested_fields", "题面要求标称、最低和最高电压，分别对应三种属性。"),
}
NOTES = {
    "RQ2-RNG-02": "软件名对应software/PULSE，computer_system对应PC类型，按原问题语义排除后者。",
    "RQ2-WRS-03": "同一源字段完整保留H+V两组成对选项；未截取某一选项或改成连续范围。",
    "RQ2-WRS-05": "问题索取电压及其容差；voltage字段已含两者，frequency为另一个参数。",
    "RQ2-MRR-03": "遵守已采用的原评分澄清：16至最多256完整回答单项范围，一般组合脚注无需额外复述；不作任意组合可用断言。",
    "RQ2-RNG-05": "沿用既有读法的度符号规范化；源PDF提取为字母o，原标注已说明。",
    "RQ2-JRC-04": "整段value_text保留原题要求的全部离散选项，未截取单项。",
    "RQ2-JRC-05": "display NWZ-164为题面指定的部件，effective diameter为所问参数；未把显示器型号当作直径答案。",
    "RQ2-FUR-02": "完整LAN字段含接口数量及100Base-TX标准，可回答所问标准；以完整源字段字符串输出，不抽改子字符串。",
}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compile_program(question, record):
    program = []
    def add(function, inputs, dependencies=None):
        program.append({"function": function, "inputs": inputs,
                        "dependencies": ([] if not program else [len(program)-1]) if dependencies is None else dependencies})
        return len(program)-1
    add("FindAll", [], []); add("FilterConcept", ["Specification reading"])
    family_handle = add("FilterStr", ["family_id", question["family_id"]])
    subject = SUBJECTS.get(question["question_id"])
    if subject:
        add("Find", [subject], [])
        linked = add("Relate", ["has specification", "forward"])
        add("And", [], [family_handle, linked])
    add("FilterStr", ["component", record["component"]])
    add("FilterStr", ["attribute", record["attribute"]])
    for key, value in CONDITIONS.get(question["question_id"], []):
        assert {"dimension": key, "value": value} in record["conditions_all"]
        add("FilterStr", ["condition:"+key, value])
    add("QueryAttr", ["value_text"])
    assert all(p["inputs"][0] not in {"record_id", "value_text", "source_record_json", "source_chunk", "citation_json"}
               for p in program if p["function"].startswith("Filter"))
    return validate_program(program)


def build():
    snapshot, chunks, source_paths = load_snapshot()
    records = {r["record_id"]: r for r in snapshot}
    selection = json.loads(QUESTIONS.read_text())
    questions, inputs = [], {str(p): sha(p) for p in [QUESTIONS, SELF, *source_paths, *RUBRICS]}
    for packet in selection["accepted_packets"]:
        path = Path(packet["path"]); assert sha(path) == packet["sha256"]
        questions.extend(json.loads(path.read_text())["questions"]); inputs[str(path)] = sha(path)
    assert len(questions) == len({q["question_id"] for q in questions}) == 96
    assert len(TARGETS) == 45 and len(EXCLUDED) == 15
    assert set(TARGETS).isdisjoint(EXCLUDED)
    adopted = json.loads(RUBRICS[0].read_text())
    assert adopted["decision"] == "adopt_author_rubric_response_without_changing_questions_or_values"
    assert "RQ2-MRR-03" in adopted["affected_questions"]
    for q in questions:
        for support in q["support"]:
            chunk = chunks[support["chunk_id"]]
            assert support["text_sha256"] == chunk["text_sha256"]
            for span in support["spans"]:
                assert chunk["text"][span["start"]:span["end"]] == span["quote"]
    graph, _, _ = build_graph(snapshot)
    graph_sha = hashlib.sha256(compact(graph).encode()).hexdigest()
    ledger = []
    with tempfile.TemporaryDirectory(prefix="radar_mechanism_semantic_cpu_") as folder:
        path = Path(folder)/"kb.json"; path.write_text(compact(graph))
        executor = KoPLExecutor(path)
        for q in questions:
            ident = q["question_id"]
            row = {"parent_question_id": ident, "mechanism_id": "RKM-"+ident,
                "family_id": q["family_id"], "primary_type": q["primary_type"],
                "question_zh": q["question_zh"], "question_sha256": q["question_sha256"],
                "question_support": deepcopy(q["support"]), "selected_for_mechanism": False,
                "target_record_ids": [], "reference_program": None, "answer_literal": None,
                "mechanism_variant": True, "original_question_modified": False,
                "answer_mode": "return complete source value_text verbatim; a separately identified mechanism task",
                "human_review_completed": False, "review_origin": "AI source-only semantic admission"}
            if q["primary_type"] not in TYPES:
                row.update(scope="outside_predeclared_task_scope", decision="excluded", semantic_eligibility="not_assessed",
                    reason="原表格绑定/有界列表类型不在本轮预先限定范围；未据此断言该题在KoPL中不可表达。",
                    reason_code="outside_predeclared_task_scope", semantic_completeness=None)
            elif ident in EXCLUDED:
                code, reason = EXCLUDED[ident]
                row.update(scope="in_scope", decision="excluded", semantic_eligibility="not_admitted",
                    reason=reason, reason_code=code, semantic_completeness=False)
            else:
                assert ident in TARGETS, ident
                target = records[TARGETS[ident]]; assert target["family_id"] == q["family_id"]
                program = compile_program(q, target); episode = Episode(executor)
                for step in program[:-1]:
                    observation = episode.step(**step); assert observation["ok"], (ident, observation)
                selected = list(episode.handles[program[-1]["dependencies"][0]].value[0])
                assert selected == [reading_id(target["record_id"])], (ident, selected)
                observation = episode.step(**program[-1]); assert observation["ok"]
                assert episode.finish(len(episode.handles)-1)["ok"]
                assert episode.prediction == target["value"]["text"], (ident, episode.prediction)
                assert len(program)-3 >= 2 and episode.calls <= 24
                row.update(scope="in_scope", decision="eligible", semantic_eligibility="eligible", semantic_completeness=True,
                    reason_code="single_reading_complete_literal_under_original_rubric",
                    reason=NOTES.get(ident, "所问主体/部件/参数及题面给定条件对应唯一读法，其完整value_text覆盖所问事实。"),
                    target_record_ids=[target["record_id"]], reference_program=program, answer_literal=target["value"]["text"],
                    source_record_citation=deepcopy(target["citation"]), source_record_locator=target["locator"],
                    source_value_form=target["value"]["form"], source_subjects=target["subjects"],
                    source_component=target["component"], source_attribute=target["attribute"],
                    subject_selector=SUBJECTS.get(ident), condition_selectors=CONDITIONS.get(ident, []),
                    queryattr_input_reading_count=1, reference_calls_including_finish=episode.calls,
                    remaining_substantive_steps_after_family_prefix=len(program)-3,
                    record_id_or_target_value_filter_used=False)
            ledger.append(row)
    # Predeclared selection: first eligible parent ID within every family/type cell.
    cells = defaultdict(list)
    for row in ledger:
        if row["decision"] == "eligible": cells[(row["family_id"], row["primary_type"])].append(row)
    for rows in cells.values():
        sorted(rows, key=lambda x: x["parent_question_id"])[0]["selected_for_mechanism"] = True
    selected = [r for r in ledger if r["selected_for_mechanism"]]
    assert len(selected) <= 24
    for p in ("experiments/radar_domain/kopl_record_bridge.py", "experiments/agent_feedback/environment.py",
              "experiments/condition_consistency/executor.py"):
        inputs[p] = sha(p)
    report = {"schema": "radar_kopl_mechanism_eligibility_v1", "date": "2026-12-09", "status": "cpu_semantic_admission_completed",
        "question_count": 96, "source_readings": 502, "graph_semantic_sha256": graph_sha,
        "selection_rule": "One earliest lexicographic eligible parent_question_id per (family_id, original primary_type); no backfill; at most 24.",
        "allowed_original_types": sorted(TYPES), "records": ledger, "inputs_sha256": inputs,
        "model_outputs_read_by_script": False, "new_model_runs": 0, "new_training_runs": 0,
        "final_24_plus_12_opened": False, "original_96_questions_or_scores_modified": False,
        "human_review_completed": False, "not_an_end_to_end_score": True}
    counts = dict(Counter(r["decision"] for r in ledger))
    summary = {"schema": "radar_kopl_mechanism_eligibility_summary_v1", "date": "2026-12-09", "status": report["status"],
        "questions_reviewed": 96, "source_readings": 502, "decisions": counts,
        "excluded_by_reason": dict(Counter(r["reason_code"] for r in ledger if r["decision"] == "excluded")),
        "eligible_by_type": dict(Counter(r["primary_type"] for r in ledger if r["decision"] == "eligible")),
        "selected_count": len(selected), "selected_parent_ids": [r["parent_question_id"] for r in selected],
        "selected_by_family": dict(Counter(r["family_id"] for r in selected)),
        "selected_by_type": dict(Counter(r["primary_type"] for r in selected)),
        "empty_family_type_cells_not_backfilled": 24-len(selected),
        "all_eligible_references_executed": counts["eligible"], "all_queryattr_inputs_singleton": True,
        "graph_semantic_sha256": graph_sha, "graph_or_executor_modified": False,
        "all_question_source_spans_verified": True, "original_adjudication_preserved": True,
        "source_reading_selector_uses_record_id_or_target_value": False,
        "new_model_runs": 0, "new_training_runs": 0, "final_24_plus_12_opened": False,
        "human_reviews_completed": 0, "inputs_sha256": inputs}
    return report, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--check", action="store_true")
    args = parser.parse_args(); report, summary = build()
    content = json.dumps(report, ensure_ascii=False, indent=2)+"\n"
    summary["private_ledger"] = {"path": str(PRIVATE), "sha256": hashlib.sha256(content.encode()).hexdigest()}
    public = json.dumps(summary, ensure_ascii=False, indent=2)+"\n"
    if args.check:
        assert PRIVATE.read_text() == content and PUBLIC.read_text() == public
    else:
        PRIVATE.parent.mkdir(parents=True, exist_ok=True); PUBLIC.parent.mkdir(parents=True, exist_ok=True)
        with PRIVATE.open("x") as stream: stream.write(content)
        with PUBLIC.open("x") as stream: stream.write(public)
    print(json.dumps({k: summary[k] for k in ("status", "decisions", "selected_count", "selected_by_type", "selected_by_family")}, ensure_ascii=False))


if __name__ == "__main__": main()
