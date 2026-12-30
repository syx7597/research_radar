"""Post-hoc full-QA path accounting for fixed A/C/E checkpoints. No model execution.

Run with Python 3.10+ from a checkout containing the archived predictions and
the project's official KQA comparison code. Output contains no questions.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.condition_consistency.executor import compare_answers


def read_jsonl(name, expected):
    data = (ROOT / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Input changed: {name}")
    return [json.loads(line) for line in data.splitlines()]


def append(terms, action):
    deps = action["dependencies"]
    if any(type(d) != int or not 0 <= d < len(terms) for d in deps):
        raise ValueError("Invalid dependency on an accepted action")
    terms.append((action["function"], tuple(action["inputs"]), tuple(terms[i] for i in deps)))


def classify(row, gold):
    reference = gold["program"]
    expected = [("step", action) for action in reference]
    expected.append(("finish", {"answer_handle":len(reference)-1}))
    events = row["events"]
    k = 0
    for event, action in zip(events, expected):
        if not event["observation"]["ok"] or (event["tool"],event["arguments"]) != action:
            break
        k += 1
    ref, actual, ancestry = [], [], []
    for item in reference:
        append(ref,item)
    final = None
    for pos,event in enumerate(events):
        obs = event["observation"]
        if not obs["ok"]:
            continue
        item = event["arguments"]
        if event["tool"]=="finish":
            assert pos==len(events)-1 and obs["answer"]==row["prediction"]
            final=item["answer_handle"]
            continue
        assert event["tool"]=="step" and obs["handle"]==len(actual)
        append(actual,item)
        deps = item["dependencies"]
        ancestry.append({obs["handle"]}.union(*(ancestry[d] for d in deps)))
    assert (final is None)==(row["prediction"] is None)
    is_right = bool(compare_answers(gold["answer"],row["prediction"]))
    exact = len(events)==k==len(expected)
    root_match = final is not None and actual[final]==ref[-1]
    if exact:
        assert root_match
    if not is_right:
        return "not_correct",False,False
    if exact:
        return "identical_calls",False,False
    if not root_match:
        return "different_root",False,False
    diverged = 0 < k < len(events) and events[k]["tool"]=="step" and events[k]["observation"]["ok"]
    reused = diverged and k not in ancestry[final] and min(ancestry[final])<k
    specific = reused and any(
        h < k and actual[h][0] != "FindAll" for h in ancestry[final]
    )
    return "other_calls_same_root", bool(reused), bool(specific)


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    prior = ROOT / "reports/thesis_review_20261229/public/audit.json"
    old = json.loads(prior.read_text())
    name="data/agent_feedback/holdout.gold.jsonl"
    gold=read_jsonl(name,old["gold_pins"][name])
    assert len(gold)==len({r["id"] for r in gold})==2000
    arms={}
    pins={name:old["gold_pins"][name]}
    overlap = {}
    for arm in ("A","E","C"):
        ids = []
        for seed in ("20261003","20261004"):
            label=arm+"_"+seed
            files=sorted(k for k in old["pins"] if "/predictions/"+label in k)
            assert len(files)==(2 if arm=="E" else 1)
            rows=[]
            for file in files:
                rows.extend(read_jsonl(file,old["pins"][file]))
                pins[file]=old["pins"][file]
            counts=Counter()
            ids.append(set())
            for pred,g in zip(rows,gold,strict=True):
                assert pred["id"]==g["id"]
                category,reuse,specific=classify(pred,g)
                counts[category]+=1
                if reuse:
                    ids[-1].add(g["id"])
                    # Check that the extra call preceded the end of the
                    # reference computation, not merely its submission.
                    assert any(
                        (e["tool"], e["arguments"], e["observation"]["ok"]) != ("step", action, True)
                        for e,action in zip(pred["events"],g["program"])
                    )
                counts['successful_divergence_bypassed_with_prefix']+=int(reuse)
                counts['used_non_findall_prefix_result']+=int(specific)
            base=old["outcomes"]["full_from_start"][label]
            assert counts['not_correct']==2000-base["answer"]
            assert counts["identical_calls"]+counts["other_calls_same_root"]==base["exact_and_answer"]
            assert counts['successful_divergence_bypassed_with_prefix']<=counts["other_calls_same_root"]
            arms[label]=dict(counts)
        overlap[arm] = dict(distinct_questions=len(ids[0]|ids[1]),
                            both_seeds=len(ids[0]&ids[1]))
    sums={a:{k:sum(arms[a+'_'+s][k] for s in ('20261003','20261004')) for k in next(iter(arms.values()))}
          for a in ('A','C','E')}
    report=dict(analysis='Post hoc descriptive outcome counts on the original full QA project holdout.',
        date='2026-12-30',questions=2000,shared_initialization=True,observations_per_group=4000,
        categories=['identical_calls','other_calls_same_root','different_root','not_correct'],
        nested_event='Within correct, non-identical calls with the same ordered root, require a nonempty successful reference prefix, a successful first divergent step, use of a prefix handle, and exclusion of that step handle from final dependencies.',
        unit='Non-independent observations over two continuation seeds. All rows retained. No claim of causal attribution or inference-time access to reference.',
        nested_event_by_question=overlap, prediction_rows=12000, new_model_runs=0, by_checkpoint=arms, by_training_group=sums,
        prior_sha256=hashlib.sha256(prior.read_bytes()).hexdigest(),inputs_sha256=pins,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (HERE/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(arms))
    print(json.dumps(sums))


if __name__ == '__main__':
    main()
