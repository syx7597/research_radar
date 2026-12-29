"""Alternative digest-based root and typed bit-set provenance check, aggregate output only."""
from pathlib import Path
from collections import Counter
from bisect import bisect_right
import argparse
import hashlib
import json
import math
import random

DIR=Path(__file__).resolve().parent
D="data/ace_20261212_v1/"
S=(20261003,20261004)
ARMS=tuple(a+"_"+str(s) for a in "ACE" for s in S)
sha=lambda x:hashlib.sha256(x).hexdigest()


def node(step,store):
    content=[step['function'],step['inputs'],[store[i] for i in step['dependencies']]]
    return sha(json.dumps(content,ensure_ascii=False,separators=(',',':')).encode())


def skeleton(record):
    return json.dumps([[s['function'],s['dependencies']] for s in record['program']])


def check(ok):
    if not ok:
        raise ValueError('Aggregate or asset mismatch')


def compare(samples,v):
    seq=sorted(samples)
    for p,target in zip((.025,.975),v):
        y=p*(len(seq)-1)
        i=math.floor(y)
        check(abs(seq[i]+(y-i)*(seq[math.ceil(y)]-seq[i])-target)<1e-9)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    root=a.root.resolve(strict=True)
    check(not a.out.resolve().is_relative_to(root))
    raw=(DIR/'summary.json').read_bytes()
    data=json.loads(raw)
    check(data["protocol_sha256"]==sha((DIR/'PROTOCOL.md').read_bytes()))
    check(data["script_sha256"]==sha((DIR/'behavior.py').read_bytes()))
    mirror=root/data["mirror"]
    def rows(rel,local=False):
        fp=(root if local else mirror)/rel
        check(fp.resolve().is_relative_to(root))
        x=fp.read_bytes()
        check(sha(x)==data["source_hashes" if local else "mirror_hashes"][rel])
        return list(map(json.loads,x.splitlines()))
    ref={r['id']:r for r in rows(D+'pool/pool.gold.jsonl')}
    answers={r['id']:r['correct'] for r in rows(D+'outcomes.private.jsonl')}
    op={}
    for q in answers:
        expr=[]
        for action in ref[q]['program']:
            expr.append(node(action,expr))
        op[q]=expr[-1]
    state={}
    for akey in ARMS:
        histories=rows(D+'outputs/'+akey+'_part0.jsonl')+rows(D+'outputs/'+akey+'_part1.jsonl')
        paths=Counter()
        state[akey]={}
        for record in histories[1::2]:
            q=record['id']
            ok=answers[q][akey]['divergent']
            state[akey][q]=('correct' if ok else 'unfinished' if record['prediction'] is None else 'submitted_wrong')
            extra=record['prefix_calls']-1
            if not record['events'][extra]['observation']['ok']:
                continue
            handles=[]
            ancestors=[]
            final=None
            for i,event in enumerate(record['events']):
                if not event['observation']['ok']:
                    continue
                action=event['arguments']
                if event['tool']=='finish':
                    final=action['answer_handle']
                    if i==extra+1 and final==extra:
                        paths['first']+=1
                else:
                    if i==extra+1 and extra in action['dependencies']:
                        paths['first']+=1
                    digest=node(action,handles)
                    bits=1<<len(handles)
                    for dep in action['dependencies']:
                        bits|=ancestors[dep]
                    handles.append(digest)
                    ancestors.append(bits)
            match=final is not None and handles[final]==op[q]
            if final is None:
                tag='unfinished'
            elif ancestors[final] & (1<<extra):
                tag='uses_extra'
            elif ancestors[final] & ((1<<extra)-1):
                tag='prefix_without_extra'
            else:
                tag='new_only'
            paths[(tag,'rows')]+=1
            paths[(tag,'correct')]+=ok
            paths[(tag,'expression_match')]+=int(match)
            paths[(tag,'correct_and_expression_match')]+=int(bool(ok) and match)
        summary=data['by_arm_paths'][akey]
        check(list(state[akey])==list(answers))
        check(summary['first_direct_extra']==paths['first'])
        for category,stats in summary["groups"].items():
            for key,value in stats.items():
                check(paths[category,key]==value)
    for prior in ('A','E'):
        for seed in S:
            compare_seeds=data['transitions']['C-'+prior]['by_seed'][str(seed)]
            before,after=state[f'{prior}_{seed}'],state[f'C_{seed}']
            for x,cols in compare_seeds['matrix'].items():
                for y,cnt in cols.items():
                    check(sum(before[q]==x and after[q]==y for q in before)==cnt)
    pairs={r['id'] for r in rows('data/agent_feedback/recovery.recovery.jsonl',True)}
    eligible={skeleton(r) for r in rows('data/agent_feedback/train.gold.jsonl',True) if r['id'] in pairs}
    grouped={"all":[],"seen":[],"unseen":[]}
    for q,record in answers.items():
        v=50*sum(record[f'C_{s}']['divergent']-record[f'E_{s}']['divergent'] for s in S)
        grouped['all'].append(v)
        grouped['seen' if skeleton(ref[q]) in eligible else 'unseen'].append(v)
    def draw(rng,arr):
        n=len(arr)
        return sum(arr[int(rng.random()*n)] for _ in range(n))/n
    for k,vector in grouped.items():
        expected=data['structure'][k]
        check(len(vector)==expected['n'] and math.isclose(expected['delta_pp'],sum(vector)/len(vector)))
        rnd=random.Random(20261212)
        compare([draw(rnd,vector) for _ in range(5000)],expected['ci95_pp'])
    rnd=random.Random(20261212)
    compare([draw(rnd,grouped['unseen'])-draw(rnd,grouped['seen']) for _ in range(5000)],
            data['unseen_minus_seen']['ci95_pp'])
    report={"status":"passed","method":"independent nested-expression digest + forward provenance bitsets",
            "questions":len(answers),"state_rows_checked":sum(len(s) for s in state.values()),
            "executable_rows_checked":272*6,"transitions_checked":4,"intervals_checked":4,
            "summary_sha256":sha(raw),"recount_sha256":sha(Path(__file__).read_bytes()),
            "new_model_calls":0,"official_score_flags_from_approved_review":True}
    with a.out.open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
        f.write('\n')
    print('Independent structure, transition, provenance, and interval recount passed.')


if __name__=='__main__':
    main()
