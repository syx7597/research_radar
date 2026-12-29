"""Independent partition and interval check."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import math
import random


def verify(ok):
    if not ok:
        raise ValueError("Sensitivity recount mismatch")


def h(raw):
    return hashlib.sha256(raw).hexdigest()


def identical(left,right):
    if type(left) is not type(right):
        return False
    if isinstance(left,dict):
        return set(left)==set(right) and all(identical(left[k],right[k]) for k in left)
    if isinstance(left,list):
        return len(left)==len(right) and all(identical(x,y) for x,y in zip(left,right))
    return left==right


def sampling(margins):
    n=len(margins)
    result=[]
    random_f=random.Random(20261212).random
    for repeat in range(5000):
        result.append(50*sum(margins[int(random_f()*n)] for _ in range(n))/n)
    return result


def interval(vals):
    v=sorted(vals)
    return [v[124]*.025+v[125]*.975,v[4874]*.975+v[4875]*.025]


def limits(vals,expected):
    verify(all(math.isclose(a,b,abs_tol=1e-9) for a,b in zip(interval(vals),expected)))


def recount(mirror,report):
    def read(key):
        path=mirror/key
        verify(path.resolve().is_relative_to(mirror))
        raw=path.read_bytes()
        verify(h(raw)==report["source_sha256"][key])
        return raw.splitlines()
    lines=read("data/ace_20261212_v1/accepted.states.jsonl")
    results=read("data/ace_20261212_v1/outcomes.private.jsonl")
    verify(len(lines)==560 and len(results)==280)
    positive=set();empty=set();same=set();repeat=set();rejected=set()
    point=[]
    for i,(state,flag) in enumerate(zip(lines[1::2],results,strict=True)):
        # Discard the entire embedded dialogue before decoding tool events.
        row=json.loads(b'{'+state[:state.index(b', "messages":')][1:]+state[state.index(b', "events":'):])
        label=json.loads(flag)
        verify(row["condition"]=="divergent" and row["id"]==label["id"])
        prev,cur=row["events"][-2:]
        if prev["tool"]==cur["tool"] and identical(prev["arguments"],cur["arguments"]):
            repeat.add(i)
        obs=cur["observation"]
        if not obs["ok"]:
            rejected.add(i)
        else:
            if obs["type"] in ("entities","entities_with_facts"):
                (positive if obs["count"] else empty).add(i)
            prev_o=prev["observation"].copy()
            cur_o=obs.copy()
            verify(prev_o.pop("handle")+1==cur_o.pop("handle"))
            if identical(prev_o,cur_o):
                same.add(i)
        point.append([(label['correct']['C_'+s]['divergent'],label['correct']['E_'+s]['divergent'])
                      for s in ('20261003','20261004')])
    all_ids=set(range(280))
    ok=all_ids-rejected
    groups={"all":all_ids,"rejected":rejected,"empty_entities":empty,"other_success":ok-empty,
            "positive_entities":positive,"value_answer":ok-empty-positive,
            "repeat":repeat,"different":all_ids-repeat,"same_display":same,"different_display":ok-same,
            "repeat_same":repeat&same,"repeat_different":(ok&repeat)-same,
            "different_same":same-repeat,"different_different":ok-same-repeat,
            "positive_different_action_and_display":positive-repeat-same}
    verify(set(groups)==set(report["group_results"]))
    vectors={}
    for key,indices in groups.items():
        row=report["group_results"][key]
        n=len(indices)
        verify(n==row['questions'] and row["estimable"]==bool(n))
        if not indices:
            continue
        pairs=[point[i] for i in sorted(indices)]
        values=[sum(x-y for x,y in seedpairs) for seedpairs in pairs]
        vectors[key]=values
        verify(sum(values)==row["net"])
        verify(abs(50*sum(values)/n-row["delta_pp"])<1e-9)
        verify(row["reverse_any"]==sum(min(x-y for x,y in p)==-1 for p in pairs))
        verify(row["reverse_both"]==values.count(-2))
        for i,s in enumerate(("20261003","20261004")):
            observations=[p[i] for p in pairs]
            cells=Counter(observations)
            verify(row["seeds"][s]==dict(C=sum(a for a,_ in observations),E=sum(b for _,b in observations),
                    wins=cells[1,0],losses=cells[0,1],tied=cells[0,0]+cells[1,1]))
        limits(sampling(values),row["ci95_pp"])
    rng=random.Random(20261212)
    def resample(key):
        values=vectors[key]
        return 50*sum(values[math.floor(len(values)*rng.random())] for _ in range(len(values)))/len(values)
    gaps=[resample('other_success')-resample('empty_entities') for _ in range(5000)]
    limits(gaps,report['other_success_minus_empty']['ci95_pp'])
    return dict(total_definitions=len(groups),nonempty=len(vectors),intervals_checked=len(vectors)+1)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    root=a.root.resolve(strict=True)
    here=Path(__file__).resolve().parent
    data=(here/'summary.json').read_bytes()
    s=json.loads(data)
    verify(h((here/'PROTOCOL.md').read_bytes())==s['protocol_sha256'])
    verify(h((here/'analyze.py').read_bytes())==s['analysis_sha256'])
    verify(not a.out.resolve().is_relative_to(root))
    mirror=(root/'data/ace_20261212_v1/mirrors/1797106441579905000').resolve(strict=True)
    verify(mirror.is_relative_to(root))
    audit=recount(mirror,s)
    audit.update(status="passed",method="independent typed structure comparison, set partitions, joint paired resampling",
                 summary_sha256=h(data),script_sha256=h(Path(__file__).read_bytes()),model_calls=0,
                 gold_labels_opened=False,approved_correctness_flags_used=True)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(audit,f,indent=2)
        f.write("\n")
    print(audit)


if __name__=="__main__":
    main()
