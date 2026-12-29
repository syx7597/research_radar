"""Independent token/length feasibility review of fixed historical KoPL targets.

Uses only the prior 2,400-question histories and approved public inputs. No
training, generative model, network, new candidate pool or domain records.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ARMS = ("prefix", "ordered", "dag")
HIST = "results/agent_feedback/rebuild_20261130_v2/same_state_recheck_v1/"
OLD_LABELS = "data/agent_feedback/same_state_v1/pool.gold.jsonl"
BASE = "models/qwen2.5-3b-instruct"
ENGINE = "external/kqa_pro_baselines/"
MODEL_HASHES = {
    "tokenizer.json":"c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json":"5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "config.json":"eed00b17e22553979d090fa492e587e92885e328914c8e0b0b78f0a0d3576b3b",
}
REG = "0f610ab6d1e8d2c2cbf2a43413d26099a50553c02f52b48ce32b451c3e4c9ea4"
DAG_HASH = "918435f11a3ce323d5c90ab82c0ff03f7d4737e518074f81eb0b7609c644e63c"
SUMMARY = "5cd7f82477cac265c2ce4711a4bba180cbcb68d4f15cdaaed9af86e29c583355"
STATE_HASH = "1a2d3cd3169acc0e01c32a8877d3fe4738cfb3f2c8bd911f5e54208ea6524105"
TRAINING_HASH = "f65cee1dc9b71cd85f472aa287affc78d5fd69b3c83f12af6471738d76a3241e"
SIZES = ("calls", "train_input", "supervised", "action_targets", "done_targets",
         "maximum_turn", "initial_prompt", "reference_prefill_sum", "max_prompt_plus_target")


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def obj_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),
                                    allow_nan=False).encode()).hexdigest()


def read_rows(path):
    with path.open("rb") as f:
        yield from map(json.loads,f)


def atomic_write(path, data):
    with path.open('x',encoding='utf-8') as out:
        out.write(data)


def inputs(root, study, dag):
    require(os.environ.get("PYTHONHASHSEED")=="20261003","Use PYTHONHASHSEED=20261003")
    require(sha(HERE/"PROTOCOL.md")==REG,"Changed pre-analysis rules")
    require(sha(dag/"summary.json")==SUMMARY and sha(dag/"states.jsonl")==STATE_HASH,"Changed DAG output")
    original=json.loads((dag/"summary.json").read_text())
    require(original["script_sha256"]==DAG_HASH==sha(study/"experiments/recovery_ace/repair_dag.py"),
            "DAG version mismatch")
    require(original["states_sha256"]==STATE_HASH and original["max_calls"]==24,"Frozen states differ")
    code = {**original["code_sha256"],"experiments/agent_feedback/training_data.py":TRAINING_HASH}
    for name,h in code.items():
        require(sha(study/name)==h,"Execution code differs")
    wanted=[OLD_LABELS,HIST+"collector_0.jsonl",HIST+"collector_1.jsonl","datasets/kqa_pro/kb.json",
            ENGINE+"evaluate.py",ENGINE+"Program/executor_rule.py",ENGINE+"utils/value_class.py"]
    pins={name:original["inputs_sha256"][name] for name in wanted}
    pins.update({BASE+"/"+name:h for name,h in MODEL_HASHES.items()})
    for name,h in pins.items():
        require(sha(root/name)==h,"Historical input differs: "+name)
        if name.startswith(ENGINE):
            require(sha(study/name)==h,"Engine source differs")
    require(not (root/BASE/"chat_template.jinja").exists(),"New chat template present")
    subset=[r for r in read_rows(dag/"states.jsonl") if r["group"]=="rebuild_pool" and
            r["t"]==4 and r["replay"]=="exact" and r["status"]=="eligible"]
    require(len(subset)==len({r["qid"] for r in subset})==371,"Wrong historical cohort")
    expected=original["groups"]["rebuild_pool"]["offsets"]["4"]["strict"]
    return subset,expected,pins,code


def reconstruct(ex, row, record, gold, module):
    """Verify the full recorded history, reference and first divergent point."""
    from experiments.agent_feedback.environment import Episode, prompt_messages
    from experiments.agent_feedback.inference import execute_response
    from experiments.condition_consistency.executor import compare_answers, validate_program
    h=row['handoff_calls']
    require(row["k"]+5==h and h<record["calls"]==row["history_calls"] and row["remaining"]==24-h,
            "Handoff mismatch")
    require(record['messages'][:2]==prompt_messages(gold['question']) and
            len(record['messages'])==2+2*len(record["events"]),"Original question history")
    ep=Episode(ex)
    state=None
    for j, event in enumerate(record['events']):
        msg,tool=record['messages'][2+j*2:4+j*2]
        require(msg['role']=="assistant" and tool['role']=="tool" and not ep.done,"Bad turn ordering")
        observed=execute_response(ep,msg['content'])
        require(observed==json.loads(tool['content']) and event==ep.events[-1],"Historical event differs")
        if j+1==h:
            state=copy(ep)
            state.events=ep.events.copy()
            state.handles=ep.handles.copy()
    require(state is not None and not state.done and state.calls==h,"Cannot resume terminal history")
    require(ep.prediction==record["prediction"] and not compare_answers(gold["answer"],ep.prediction),
            "I execution did not reproduce a failure")
    ref=Episode(ex)
    for action in validate_program(gold['program']):
        require(ref.step(**action)["ok"],"Reference rejected")
    require(ref.finish(len(ref.handles)-1)["ok"] and compare_answers(gold['answer'],ref.prediction),
            "Reference did not solve query")
    require(len(ref.handles)==row["steps"] and module.common(ep.events,ref.events)==row["k"],
            "Reference or divergence changed")
    return state,ref,record["messages"][:2+h*2]


def expr(handles):
    out=[]
    for handle in handles:
        out.append((handle.function,tuple(handle.inputs),tuple(out[x] for x in handle.dependencies)))
    return out


def trace(state, reference, prefix, proof, strategy, module, answer):
    """Serialize only the new actions, reusing the exact recorded history."""
    from experiments.agent_feedback.environment import call_message, compact
    from experiments.agent_feedback.inference import execute_response
    from experiments.condition_consistency.executor import compare_answers
    ep=copy(state)
    ep.events,ep.handles=state.events.copy(),state.handles.copy()
    ep.max_calls=state.calls+len(reference.handles)+1
    messages=prefix.copy()
    mask=[False]*len(messages)
    def call(name,args):
        assistant=call_message(name,args)
        require(not ep.done,"Premature termination")
        obs=execute_response(ep,assistant["content"])
        require(obs['ok'],"Invalid suffix operation")
        messages.extend([assistant,{"role":"tool","content":compact(obs)}])
        mask.extend([True,False])
        return obs
    ref_expr=expr(reference.handles)
    actual_expr=expr(ep.handles)
    mapping=[]
    require(len(proof["witness"])==len(reference.handles),"Incomplete witness")
    for j,(position,u,origin) in enumerate(proof["witness"]):
        require(position==j and type(u) is int and 0<=u<=len(ep.handles),"Illegal witness")
        node=reference.handles[j]
        if origin=="new":
            require(u==len(ep.handles),"Incorrect new handle")
            deps=[mapping[x] for x in node.dependencies]
            obs=call("step",dict(function=node.function,inputs=node.inputs,dependencies=deps))
            require(obs["handle"]==u,"Issued handle mismatch")
            actual_expr.append((node.function,tuple(node.inputs),tuple(actual_expr[x] for x in deps)))
        else:
            require(origin in ("prefix","late","prefix_duplicate_expression","new_duplicate_expression")
                    and u<len(ep.handles),"Reuse target missing")
        require(actual_expr[u]==ref_expr[j] and module.equal(ep.handles[u].value,node.value),
                "Witness differs in expression or typed internal value")
        mapping.append(u)
    call("finish",{"answer_handle":mapping[-1]})
    suffix=ep.events[state.calls:]
    require(ep.done and ep.selected==mapping[-1] and ep.prediction==reference.prediction
            and compare_answers(answer,ep.prediction),"Answer mismatch or missing finish")
    require((len(suffix)<=24-state.calls)==proof["fits"] and len(suffix)==proof["calls"]
            and obj_hash(suffix)==proof["suffix_sha256"],"Recorded calls or suffix digest mismatch: "+strategy)
    messages.append({"role":"assistant","content":"Done."})
    mask.append(True)
    return {"messages":messages,"supervise":mask},len(suffix)


def tokens(tk, row, calls, state):
    from experiments.agent_feedback.training_data import tokenize_trajectory
    # Exactly the non-truncated action-only training template. Its spans already
    # bind each generation prompt length and each target-message end.
    try:
        encoded=tokenize_trajectory(tk,row,8192)
    except ValueError as err:
        if "Context overflow" not in str(err):
            raise
        encoded=tokenize_trajectory(tk,row,10**9)
    length=len(encoded["input_ids"])
    spans=encoded["spans"]
    require(len(spans)==calls+1 and spans[-1][0]==len(row["messages"])-1 and
            spans[-1][2]==length and spans[0][0]==2+2*state.calls,
            "Wrong suffix or Done span")
    require(all(m==2+2*(i+state.calls) for i,(m,_,_) in enumerate(spans)),
            "Nonassistant target span")
    widths=[end-begin for _,begin,end in spans]
    require(sum(widths)==encoded["supervised_tokens"] and widths[-1]>0,"Mask count differs")
    values=dict(calls=calls,train_input=length,supervised=sum(widths),action_targets=sum(widths[:-1]),
                done_targets=widths[-1],maximum_turn=max(widths[:-1]),initial_prompt=spans[0][1],
                reference_prefill_sum=sum(begin for _,begin,_ in spans[:-1]),
                max_prompt_plus_target=max(end for _,_,end in spans[:-1]))
    checks={"calls":calls+state.calls<=24,"training_context":length<=8192,
            "turn_context":values["max_prompt_plus_target"]<=8192,
            "turn_target":values["maximum_turn"]<=192,"generation_target":values["action_targets"]<=2048}
    checks["joint"]=all(checks.values())
    return {**values,"passes":checks,"prefix_ids_sha256":obj_hash(encoded["input_ids"][:spans[0][1]]),
            "serialized_sha256":obj_hash(row),"token_ids_sha256":obj_hash(encoded["input_ids"])}


def distribution(values):
    return {"total":sum(values),"mean":statistics.mean(values),"median":statistics.median(values),
            "p95":sorted(values)[math.ceil(len(values)*.95)-1],"max":max(values)}


def aggregate(rows,expected):
    n=len(rows)
    results={}
    diffs={}
    for arm in ARMS:
        stats={key:distribution([row[arm][key] for row in rows]) for key in SIZES}
        passed={k:sum(row[arm]["passes"][k] for row in rows) for k in rows[0][arm]["passes"]}
        require(stats["calls"]["total"]==expected["arms"][arm]["total"] and
                passed["calls"]==expected["arms"][arm]["fits"],"Recorded call total changed")
        results[arm]={"lengths":stats,"passed":passed}
    for other in ARMS[:-1]:
        diff={}
        for key in SIZES:
            delta=[row[other][key]-row["dag"][key] for row in rows]
            p=results[other]["lengths"][key]["total"]
            diff[key]={"reduced":sum(x>0 for x in delta),"tied":delta.count(0),
                       "increased":sum(x<0 for x in delta),"total_delta":sum(delta),
                       "pct_delta":100*sum(delta)/p if p else None,"mean_delta":sum(delta)/n}
        diffs[other+"_minus_dag"]=diff
    return {"questions":n,"arms":results,"paired_deltas":diffs}


def main():
    ap=argparse.ArgumentParser()
    for name in ("root","study","dag","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args()
    root,study,dag,out=[p.resolve() for p in (a.root,a.study,a.dag,a.out)]
    require(not out.exists() and out.is_relative_to(HERE) and not out.is_relative_to(root),"Fresh local output only")
    subset,expected,pins,code=inputs(root,study,dag)
    versions={p:importlib.metadata.version(p) for p in ("transformers","tokenizers")}
    require(versions=={"transformers":"5.18.0","tokenizers":"0.23.2"},"Wrong tokenizer runtime")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        os.environ["HF_HOME"]=tmp
        from transformers import AutoTokenizer
        tk=AutoTokenizer.from_pretrained(str(root/BASE),local_files_only=True)
        sys.path.insert(0,str(study))
        from experiments.recovery_ace import repair_dag as module
        from experiments.condition_consistency.executor import KoPLExecutor
        executor=KoPLExecutor(str(root/"datasets/kqa_pro/kb.json"),source_root=root/ENGINE)
        gold={obj_hash(r["id"])[:18]:r for r in read_rows(root/OLD_LABELS)}
        raw={obj_hash(r["id"])[:18]:r for shard in (0,1)
             for r in read_rows(root/HIST/f"collector_{shard}.jsonl")}
        require(raw.keys()==gold.keys() and len(raw)==2400,"ID mismatch or digest collision")
        rows=[]
        for i,sample in enumerate(subset,1):
            q=sample["qid"]
            require(raw[q]["id"]==gold[q]["id"],"ID collision")
            state,reference,prefix=reconstruct(executor,sample,raw[q],gold[q],module)
            row={"qid":q,"t":4,"k":sample["k"],"handoff_calls":state.calls}
            for arm in ARMS:
                record,n=trace(state,reference,prefix,sample["results"][arm],arm,module,gold[q]["answer"])
                row[arm]=tokens(tk,{"id":q,**record},n,state)
            require(len({row[arm]["prefix_ids_sha256"] for arm in ARMS})==1,
                    "Paired initial token histories differ")
            rows.append(row)
            if i%50==0:
                print("Replayed and tokenized",i,"historical questions.",flush=True)
        report=aggregate(rows,expected)
        report.update(analysis="offline_historical_token_feasibility_v1",preanalysis_sha256=REG,
                      states_sha256=STATE_HASH,summary_sha256=SUMMARY,dag_code_sha256=DAG_HASH,
                      script_sha256=sha(Path(__file__)),inputs_sha256=pins,source_sha256=code,
                      tokenizers=versions,python=sys.version.split()[0],
                      execution_replays=len(rows)*len(ARMS),initial_prompt_matches=len(rows),
                      model_inference_calls=0,new_training=0,new_pool_access=False,
                      counting="Assistant tool action, finish and Done. in SFT. Exclude Done. from continuation budget.")
    out.mkdir(mode=0o700)
    atomic_write(out/"rows.jsonl","".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
    report["rows_sha256"]=sha(out/"rows.jsonl")
    atomic_write(out/"summary.json",json.dumps(report,indent=2,allow_nan=False)+"\n")
    for key in ARMS:
        print(key,report["arms"][key]["passed"],"supervised",report["arms"][key]["lengths"]["supervised"])

if __name__=="__main__":
    main()
