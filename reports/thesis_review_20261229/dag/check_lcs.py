"""Exploratory CPU audit only. Run PYTHONHASHSEED=20261003 python3 -B cache/review_20261229/dag/check_lcs.py.
No model, retokenization or new evaluation data. Sources are read-only. Only aggregate output in this directory.
"""
from pathlib import Path
from collections import Counter,defaultdict
import os,json,hashlib,sys
from copy import copy

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'experiments/recovery_ace/repair_dag.py').is_file())
sys.path.insert(0,str(ROOT))
from experiments.recovery_ace import repair_dag as base

SOURCE=ROOT/'results/agent_feedback/ace_20261212_v1/dag/run_v1'
SUMMARY='5cd7f82477cac265c2ce4711a4bba180cbcb68d4f15cdaaed9af86e29c583355'
assert __debug__ and os.environ.get('PYTHONHASHSEED')=='20261003'
assert base.sha(SOURCE/'summary.json')==SUMMARY
prior=json.loads((SOURCE/'summary.json').read_text())
assert base.sha(SOURCE/'states.jsonl')==prior['states_sha256']
assert base.sha(base.__file__)==prior['script_sha256']
assert base.MAX_CALLS==prior['max_calls']==24 and prior['primary_offset']==4
pool='data/agent_feedback/same_state_v1/pool.gold.jsonl'
files=[base.P+'collector_0.jsonl', base.P+'collector_1.jsonl']
bindings={k:v for k,v in prior['inputs_sha256'].items() if k in [pool,*files,base.KB] or k.startswith(base.BASE)}
bindings.update(prior['code_sha256'])
assert all(base.sha(ROOT/k)==v for k,v in bindings.items())
assert all(k in bindings for k in [pool,*files,base.KB])
def load(p):
    with p.open() as f:
        for line in f: yield json.loads(line)
def qid(s):return hashlib.sha256(json.dumps(s,ensure_ascii=False).encode()).hexdigest()[:18]
def expressions(nodes):
    out=[]
    for h in nodes:out.append((h.function,tuple(h.inputs),tuple(out[i] for i in h.dependencies)))
    return out

def lcs(matches,n,m):
    """Maximize number of strict one-to-one, order-preserving original-handle matches.
    Both sides may have gaps. Tie-break by lexicographic (reference index, handle index).
    """
    prev=[()]*(m+1)
    for i in range(n):
        row=[()]
        for j in range(m):
            choices=[row[j],prev[j+1]]
            if matches[i][j]:choices.append(prev[j]+((i,j),))
            row.append(min(choices,key=lambda p:(-len(p),p)))
        prev=row
    return prev[-1]

def check_one(state,ref,gold):
    target=expressions(ref.handles);observed=expressions(state.handles)
    n,m=len(target),len(observed)
    raw=[[a==b for b in observed] for a in target]
    compat=[[raw[i][j] and base.equal(ref.handles[i].value,state.handles[j].value)
             for j in range(m)] for i in range(n)]
    pairs=lcs(compat,n,m)
    assert len(pairs)==len(lcs(raw,n,m))
    # Independently recompute maximum one-to-one order-preserving size via matching-pair chain.
    lengths={}
    for i in range(n):
        for j in range(m):
            if compat[i][j]:
                lengths[i,j]=1+max((v for (p,q),v in lengths.items() if p<i and q<j),default=0)
    assert len(pairs)==max(lengths.values(),default=0)
    assert all(a[0]<b[0] and a[1]<b[1] for a,b in zip(pairs,pairs[1:]))
    chosen=dict(pairs)
    ep=copy(state);ep.handles=state.handles.copy();ep.events=state.events.copy()
    assert ep.max_calls==24
    mapped=[];expr=observed.copy()
    for i,r in enumerate(ref.handles):
        if i in chosen:
            u=chosen[i]
            assert u<m and compat[i][u]
        else:
            deps=[mapped[d] for d in r.dependencies]
            event=ep.step(r.function,r.inputs,deps)
            assert event['ok']
            u=event['handle'];assert u==len(expr) and u>=m
            expr.append((r.function,tuple(r.inputs),tuple(expr[d] for d in deps)))
        assert expr[u]==target[i] and base.equal(ep.handles[u].value,r.value)
        mapped.append(u)
    finish=ep.finish(mapped[-1]);assert finish['ok'] and ep.done and ep.selected==mapped[-1]
    assert ep.prediction==ref.prediction and base.compare_answers(gold['answer'],ep.prediction)
    cost=ep.calls-state.calls
    assert cost==1+n-len(pairs) and ep.calls<=24
    assert expressions(ep.handles)[ep.selected]==target[-1]
    return cost, len(set(target))==n, n, len(pairs),ep.calls

def main():
    selected=[q for q in load(SOURCE/'states.jsonl') if q['group']=='rebuild_pool' and q['t']==4 and q['replay']=='exact' and q['status']=='eligible']
    frozen={q['qid']:q for q in selected}
    assert len(frozen)==len(selected)==371
    golds={qid(x['id']):x for x in load(ROOT/pool) if qid(x['id']) in frozen}
    assert set(golds)==set(frozen)
    ex=base.KoPLExecutor(ROOT/base.KB,source_root=ROOT/base.BASE)
    seen=set(); stats=defaultdict(Counter); hist=Counter(); max_calls=0
    for f in files:
        for raw in load(ROOT/f):
            k=qid(raw['id'])
            if k not in frozen:continue
            assert k not in seen
            seen.add(k);q=frozen[k];gold=golds[k]
            assert not base.compare_answers(gold['answer'],raw['prediction'])
            ep,mode,_=base.replay(ex,raw,gold)
            assert mode=='exact' and ep is not None
            ref,reason=base.reference(ex,gold);assert ref is not None and reason is None
            prefix=base.common(ep.events,ref.events);assert prefix==q['k']
            state,reason=base.handoff(ep,prefix,4)
            assert state and not reason and state.calls==q['handoff_calls'] and q['remaining']==24-state.calls
            # Verify published comparison arms on the same full states, including suffix checksums and identities.
            orig={name:base.repair(state,ref,prefix,gold['answer'],name) for name in ['ordered','dag']}
            for name,arm in orig.items():assert arm==q['results'][name]
            m,unique,n,npairs,used=check_one(state,ref,gold);max_calls=max(max_calls,used)
            o=orig['ordered']['calls']; d=orig['dag']['calls']
            assert o>=m>=d
            hist[m-d]+=1
            for group in ['all',q['shape'],'unique_reference_expressions' if unique else 'repeated_reference_expressions']:
                stats[group].update(dict(n=1,ordered_prefix_calls=o,lcs_calls=m,dag_calls=d,
                         lcs_saved_vs_ordered=o-m,dag_saved_vs_lcs=m-d,dag_saved_vs_ordered=o-d,
                         lcs_shorter_vs_ordered=int(m<o),dag_shorter_vs_lcs=int(d<m),lcs_ties_dag=int(d==m),
                         typed_nodes_verified=n,original_handles_reused=npairs,
                         lcs_reference_and_official_answers_verified=1,lcs_fits_call_budget=1))
    assert seen==set(frozen)
    for s in stats.values():
        s['dag_percent_vs_lcs']=100*s['dag_saved_vs_lcs']/s['lcs_calls']
        s['dag_percent_vs_ordered']=100*s['dag_saved_vs_ordered']/s['ordered_prefix_calls']
        s['lcs_fraction_of_prior_call_savings_percent']=100*s['lcs_saved_vs_ordered']/s['dag_saved_vs_ordered'] if s['dag_saved_vs_ordered'] else None
    report={'date':'2026-12-29','status':'exploratory_posthoc_cpu_replay_verified','pre_registered':False,
          'selection':'All strict original eligible t=4 rebuilt initial model states, offset after first divergence. Same 371 of 559 failures in the previously used 2400-question pool. No new exclusions.',
          'algorithm':'Longest common subsequence between ordered reference expressions and original successful history handles, requiring recursive typed value equality. Skips allowed on both sides. Pair indices strictly increase, one original handle per matched node. Unmatched reference nodes executed in topological order. No cache hits on newly computed expressions or duplicate use of a matched handle in the matching itself. Dependencies may reference mapped handles multiple times. Ties use lexicographically smallest sequence of (reference index, history handle). Ordered expressions include function, literal inputs and ordered recursive dependencies.',
          'cost':'Number of appended successful step calls and one final finish. LCS minimum under one-to-one order-preserving reuse is 1 + reference node count - LCS length. DAG minimum under expression reuse is 1 + distinct missing expressions. Reference validation and indexing excluded in both.',
          'scope':'Offline target construction only. Does not measure token lengths for LCS, wall time, training performance, learned QA, or new data.',
          'verification':'Every original episode replay exact. Newly replayed ordered-prefix and DAG arms equal frozen witnesses and suffix checksums. LCS length cross-checked by matching-pair chain and structure-only count. Reference typed values and ordered expressions compared at every mapped node. LCS finish, official answer, reference answer and 24-call cap verified on all selected states.',
          'python':sys.version.split()[0],'PYTHONHASHSEED':os.environ['PYTHONHASHSEED'],'script_sha256':base.sha(__file__),
          'summary_sha256':SUMMARY,'original_states_sha256':prior['states_sha256'],'repair_dag_sha256':prior['script_sha256'],
          'verified_inputs':bindings,'results':stats,'lcs_minus_dag_histogram':hist,
          'maximum_lcs_calls_including_history':max_calls}
    (HERE/'aggregate.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'results':stats,'histogram':hist,'max_calls':max_calls},indent=2))
if __name__=='__main__':main()
