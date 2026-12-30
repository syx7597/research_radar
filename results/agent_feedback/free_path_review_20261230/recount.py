"""Recount only the six frozen 2,000-question runs, without model or executor replay."""
import json
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(BASE))
from experiments.condition_consistency.executor import compare_answers
DIR=Path(__file__).resolve().parent

def rows(p):
    with (BASE/p).open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

def classify(x,program,answer):
    events=x['events']
    assert len(events)==x['calls']
    assert sum(not e['observation']['ok'] for e in events)==x['invalid_calls']
    if not compare_answers(answer,x['prediction']):
        return 'wrong',False,False
    last=events[-1]
    root=x['selected_handle']
    assert last['tool']=='finish' and last['observation']['ok'] and last['arguments']=={'answer_handle':root}
    assert last['observation']['answer']==x['prediction']
    store={}
    prefix=0
    for ix,e in enumerate(events[:-1]):
        if e['tool']=='step' and e['observation']['ok']:
            j=e['observation']['handle']
            assert j==len(store)
            store[j]=e['arguments']
            if ix==prefix and ix<len(program) and store[j]==program[ix]:
                prefix+=1
    if prefix==len(program)==len(events)-1 and root==prefix-1:
        return 'exact',False,False
    # Compare the ordered rooted trees by walking pairs of corresponding nodes.
    stack=[(root,len(program)-1)]
    visited=set()
    while stack:
        j,r=stack.pop()
        if (j,r) in visited:
            continue
        visited.add((j,r))
        a=store[j]; b=program[r]
        if (a['function']!=b['function'] or a['inputs']!=b['inputs']
            or len(a['dependencies'])!=len(b['dependencies'])):
            return 'other_correct',False,False
        stack.extend(zip(a['dependencies'],b['dependencies']))
    used={j for j,r in visited}
    divergence=events[prefix]
    condition=bool(prefix>0 and divergence['tool']=='step' and divergence['observation']['ok']
                   and min(used)<prefix and divergence['observation']['handle'] not in used)
    used_prefix = {x for x in used if x < prefix}
    valid = condition and any(store[x]['function'] != 'FindAll' for x in used_prefix)
    return 'root_only',condition,valid

def main():
    gold={r['id']:(r['program'],r['answer']) for r in rows('data/agent_feedback/holdout.gold.jsonl')}
    assert len(gold)==2000
    report={}
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    expected=json.loads((DIR/'summary.json').read_text())
    labels=['identical_calls','other_calls_same_root','different_root','not_correct','successful_divergence_bypassed_with_prefix','used_non_findall_prefix_result']
    for arm in 'ACE':
        union=set()
        intersection=set(gold)
        for i,seed in enumerate([20261003,20261004],1):
            count={key:0 for key in ('exact','root_only','other_correct','wrong','root_only_prefix_skip','specific')}
            seen=set()
            observed=set()
            if arm=='E':
                paths=[f'data/ace_full_20261213_v1/predictions/E_{seed}_part{part}.jsonl' for part in [0,1]]
            else:
                paths=[f'results/agent_feedback/rebuild_20261130_v2/public_recheck_20261201_v1/predictions/{arm}_{seed}.jsonl']
            for p in paths:
                for x in rows(p):
                    assert x['id'] not in seen
                    seen.add(x['id'])
                    key,skip,specific=classify(x,*gold[x['id']])
                    count[key]+=1
                    if skip:
                        observed.add(x['id'])
                    count['root_only_prefix_skip']+=int(skip)
                    count['specific']+=int(specific)
            assert seen==gold.keys()
            assert sum(count.values())-count['root_only_prefix_skip']-count['specific']==2000
            union.update(observed)
            intersection.intersection_update(observed)
            assert dict(zip(labels,count.values()))==expected['by_checkpoint'][arm+'_'+str(seed)]
            print(arm+str(i),count)
            report[arm+str(i)]=count
        assert expected['nested_event_by_question'][arm]==dict(distinct_questions=len(union),both_seeds=len(intersection))
    with (DIR/'counts.json').open('w',encoding='utf-8') as f:
        json.dump(report,f,indent=2)
        f.write('\n')
if __name__=='__main__':
    main()
