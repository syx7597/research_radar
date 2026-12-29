"""Pre-specified, post-hoc D-only boundaries on a closed independent review.
Read two linked artifacts in one historical snapshot. No gold, questions or
new continuation predictions. Serialized message bytes are skipped directly.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
DESIGN="dfba3d40b86d4ca4b3d909fa81376c2d6952633ca1a522129c5294675351c24d"
REVIEW="results/agent_feedback/ace_20261212_v1/independent_final_review.json"
DATA="data/ace_20261212_v1/"
MIRROR=DATA+"mirrors/1797106441579905000"
STATES=DATA+"accepted.states.jsonl"
OUTCOMES=DATA+"outcomes.private.jsonl"
PINS={REVIEW:"7f884f4b4164026d280570074f0d59c832083ec7c4fe1010782f8645d0bcb8ad",
      STATES:"00f7b5d73cd73e96e383000a901238c5e7d1f2d1b75bdd5699553e1c3aaeaa1b",
      OUTCOMES:"c95f33cd7b0b850367a1e7e03e303e7d0b487132062da9f23038758530dc8304"}
SEEDS=(20261003,20261004)
RNG=20261212
B=5000


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def verified(root,name):
    path=root/name
    check(name in PINS and path.resolve().is_relative_to(root) and not path.is_symlink(),"Unexpected input")
    raw=path.read_bytes()
    check(sha(raw)==PINS[name],"Recorded artifact changed")
    return raw


def skip_prompt(line):
    a,b=b', "messages": ',b', "events": '
    check(line.count(a)==line.count(b)==1 and line.index(a)<line.index(b),"Unexpected state encoding")
    return json.loads(line[:line.index(a)]+line[line.index(b):])


def canonical(x):
    return json.dumps(x,allow_nan=False,separators=(",",":"),ensure_ascii=False,sort_keys=True)


def classification(c,d):
    k=c["prefix_calls"]
    check(k>=1 and d["prefix_calls"]==k+1 and d["events"][:-1]==c["events"]
          and len(d["events"])==k+1 and c["remaining_calls"]==d["remaining_calls"]==23-k,
          "Unpaired histories")
    prev,new=d["events"][-2:]
    check(all(step["tool"]=="step" and step["observation"]["ok"] is True and
              step["observation"]["handle"]==i for i,step in enumerate(c["events"])),"Invalid prefix")
    duplicate=canonical((prev["tool"],prev["arguments"]))==canonical((new["tool"],new["arguments"]))
    obs=new["observation"]
    check(type(obs["ok"]) is bool,"Missing action status")
    if not obs["ok"]:
        return "rejected", duplicate, None
    check(new["tool"]=="step" and obs["handle"]==k,"Divergence did not create a new handle")
    def visible(event):
        return canonical({key:value for key,value in event["observation"].items() if key!="handle"})
    same=visible(prev)==visible(new)
    if obs['type'] in {"entities","entities_with_facts"}:
        check(type(obs["count"]) is int and obs["count"]>=0,"Invalid entity count")
        kind="positive_entities" if obs["count"]>0 else "empty_entities"
    else:
        check(obs["type"] in ("value","answer"),"Unregistered observation type")
        kind="value_answer"
    return kind,duplicate,same


def interval(samples):
    ordered=sorted(samples)
    def q(f):
        scaled=(len(ordered)-1)*f
        i=math.floor(scaled)
        return ordered[i]+(ordered[math.ceil(scaled)]-ordered[i])*(scaled-i)
    return [q(.025),q(.975)]


def draw(rng,delta):
    return 50*sum(rng.choices(delta,k=len(delta)))/len(delta)


def summary(rows):
    n=len(rows)
    if not rows:
        return {"questions":0,"estimable":False},[]
    result={"questions":n,"estimable":True,"small":n<50,"seeds":{}}
    for i,seed in enumerate(SEEDS):
        c=sum(r[0][i] for r in rows)
        e=sum(r[1][i] for r in rows)
        wins=sum(r[0][i]>r[1][i] for r in rows)
        losses=sum(r[0][i]<r[1][i] for r in rows)
        result["seeds"][str(seed)]=dict(C=c,E=e,wins=wins,losses=losses,tied=n-wins-losses)
        check(c-e==wins-losses,"Paired wins mismatch")
    delta=[sum(c)-sum(e) for c,e in rows]
    cnt=Counter(delta)
    rng=random.Random(RNG)
    ci=interval([draw(rng,delta) for _ in range(B)])
    result.update(C_pct=50*sum(sum(c) for c,e in rows)/n,E_pct=50*sum(sum(e) for c,e in rows)/n,
                  net=sum(delta),delta_pp=50*sum(delta)/n,ci95_pp=ci,constant=len(cnt)==1,
                  reverse_both=cnt[-2],reverse_any=sum(any(a<b for a,b in zip(c,e)) for c,e in rows),
                  forward_both=cnt[2],reverse_question_average=cnt[-2]+cnt[-1])
    return result,delta


def analyze(root):
    check(sha((HERE/"PROTOCOL.md").read_bytes())==DESIGN,"Registration changed")
    review=json.loads(verified(root,REVIEW))
    check(review["status"]=="verified" and review["selected_pairs"]==280 and
          review["primary"]=="C-E.divergent" and review["retained_continuations"]==3360 and
          all(review["verified_sha256"][name]==PINS[name] for name in (STATES,OUTCOMES)),
          "Incomplete verification")
    mirror=(root/MIRROR).resolve(strict=True)
    check(mirror.is_relative_to(root),"Outside snapshot")
    seq=[skip_prompt(line) for line in verified(mirror,STATES).splitlines()]
    flags=list(map(json.loads,verified(mirror,OUTCOMES).splitlines()))
    check(len(seq)==560 and len(flags)==len({r["id"] for r in flags})==280,"Question coverage")
    order=["all","rejected","empty_entities","other_success","positive_entities","value_answer",
           "repeat","different","same_display","different_display","repeat_same","repeat_different",
           "different_same","different_different","positive_different_action_and_display"]
    groups={key:[] for key in order}
    for c,d,record in zip(seq[::2],seq[1::2],flags,strict=True):
        check(c["id"]==d["id"]==record["id"] and c["condition"]=="clean" and d["condition"]=="divergent",
              "State order mismatch")
        kind,repeat,same=classification(c,d)
        scores=tuple(tuple(record["correct"][f"{a}_{s}"]["divergent"] for s in SEEDS) for a in "CE")
        check(all(type(x) is int and x in (0,1) for arm in scores for x in arm),"Non-binary score")
        groups['all'].append(scores)
        groups[kind].append(scores)
        if kind in ('positive_entities','value_answer'):
            groups['other_success'].append(scores)
        action='repeat' if repeat else 'different'
        groups[action].append(scores)
        if same is not None:
            display='same' if same else 'different'
            groups[display+'_display'].append(scores)
            groups[action+'_'+display].append(scores)
            if kind=='positive_entities' and not repeat and not same:
                groups['positive_different_action_and_display'].append(scores)
    check(len(groups['rejected'])==8,"Wrong successful state count")
    def verify_sum(parent,children):
        flat=[r for child in children for r in groups[child]]
        check(Counter(groups[parent])==Counter(flat),"Disjoint partitions differ")
    verify_sum("all",["rejected","empty_entities","other_success"])
    verify_sum("other_success",["positive_entities","value_answer"])
    verify_sum("all",["repeat","different"])
    verify_sum("all",["rejected","same_display","different_display"])
    verify_sum("same_display",["repeat_same","different_same"])
    verify_sum("different_display",["repeat_different","different_different"])
    report={}
    vectors={}
    for key,rows in groups.items():
        report[key],vectors[key]=summary(rows)
    reference=review["contrasts"]["C-E"]["divergent"]
    total=report['all']
    check(total['delta_pp']==reference['delta_pp'] and
          all(abs(a-b)<1e-10 for a,b in zip(total['ci95_pp'],reference['ci95_pp'])),"Overall C-E interval")
    for seed,v in total['seeds'].items():
        for letter in ('C','E'):
            check(v[letter]==review['arm_totals'][letter+'_'+seed]['divergent']['correct'],"Arm score")
        check((v['wins'],v['losses'])==(reference['seeds'][seed]['wins'],reference['seeds'][seed]['losses']),
              "Overall seed wins or losses differ")
    high,low='other_success','empty_entities'
    contrast={"estimable":False}
    if vectors[high] and vectors[low]:
        rng=random.Random(RNG)
        boot=[draw(rng,vectors[high])-draw(rng,vectors[low]) for _ in range(B)]
        contrast=dict(estimable=True,delta_pp=report[high]['delta_pp']-report[low]['delta_pp'],
                      ci95_pp=interval(boot))
    return dict(analysis="ace_boundary_posthoc_20261213",primary_known_before_stratification=True,
                condition="divergent",group_results=report,other_success_minus_empty=contrast,
                unit="question with both continuation seeds",draws=B,seed=RNG,
                source_sha256=PINS,protocol_sha256=DESIGN,analysis_sha256=sha(Path(__file__).read_bytes()),
                mirror=MIRROR,no_new_predictions=True,no_gold_read=True,no_model_calls=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    root=args.root.resolve(strict=True)
    out=args.out.resolve()
    check(not out.is_relative_to(root) and not out.exists(),"New report outside source project required")
    report=analyze(root)
    with out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    for key,d in report['group_results'].items():
        display=[] if not d['estimable'] else [round(x,3) for x in (d["C_pct"],d["E_pct"],d["delta_pp"],*d["ci95_pp"])]
        print(key,d["questions"],display,d.get('seeds'),d.get('reverse_any'),d.get('reverse_both'))
    print(report['other_success_minus_empty'])


if __name__=='__main__':
    main()
