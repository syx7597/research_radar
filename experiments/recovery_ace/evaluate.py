"""Strict cohort assembly and joint question-level C/E, C/A and E/A analysis."""
from collections import Counter
from copy import deepcopy
import random

from experiments.agent_feedback.compare import percentile, validate_prediction
from experiments.agent_feedback.environment import compact
from experiments.agent_feedback.inference import execute_response
from experiments.agent_feedback.recovery import replay_rollout
from experiments.agent_feedback.same_state import restore
from experiments.agent_feedback.same_state_inference import validate_inventory
from experiments.condition_consistency.executor import compare_answers
from .protocol import ARMS, SEEDS, CAP, RNG, check

N,D='clean','divergent'
COST=('continuation_calls','invalid_calls','input_tokens','generated_tokens','total_tokens')


def replay_collection(executor, questions, rollouts, kind='real_model'):
    ids=[q['id'] for q in questions]
    check(ids and len(ids)==len(set(ids)) and ids==[r['id'] for r in rollouts],'Unordered or partial collection')
    for q,row in zip(questions,rollouts):
        check(set(q)=={'id','question'} and row.get('arm')=='I' and row['evidence_kind']==kind,'Bad collection identity')
        validate_prediction(row,'I')
        _,episode=replay_rollout(executor,row,q,24)
        check(episode.selected==row['selected_handle'] and row['generated_tokens']<=2048
              and sum(not e['observation']['ok'] for e in row['events'])==row['invalid_calls'],
              'Collection selection or costs differ')
        check_stop(row,24,row['calls'])


def select(states,ledger,summary):
    """Cap in pool order *after* checking every exclusion, independently of A/C/E."""
    check(summary['source_questions']==len(ledger) and len(set(a['id'] for a in ledger))==len(ledger)
          and summary['AC_predictions_used'] is False, 'Incomplete or unblinded admission ledger')
    ids=[r['id'] for r in ledger if r['eligible']]
    check(ids==summary['eligible_ids']==[r['id'] for r in states[::2]]
          and len(ids)==summary['eligible_pairs'] and len(states)==2*len(ids),'Cohort or order changed')
    if states:
        validate_inventory(states)
    report=deepcopy(summary)
    report.update(selected_pairs=min(len(ids),CAP),selected_ids=ids[:CAP],
                  excess_pairs=len(ids[CAP:]),selection_cap=CAP,
                  initial_prompt_ids_sha256={k:summary['initial_prompt_ids_sha256'][k] for k in ids[:CAP]})
    return states[:2*CAP],report


def check_stop(row,limit,n):
    reason=row['stop_reason']
    check(reason in {'finished','call_budget','context_budget','generation_budget'}
          and 0<=n<=limit and row['generated_tokens']<=2048
          and (reason!='call_budget' or n==limit)
          and (reason!='generation_budget' or row['generated_tokens']==2048),
          'Inconsistent stop reason or limit')


def replay(executor, states, predictions, kind='real_model', required=ARMS):
    """Replay actual assistant messages before opening scoring references."""
    validate_inventory(states)
    check(set(predictions)==set(required) and len(required)==len(set(required)),'Missing, extra or duplicate arms')
    for arm,rows in predictions.items():
        check(len(rows)==len(states),'Partial evaluation')
        for initial,row in zip(states,rows):
            validate_prediction(row,arm)
            m=len(initial['messages'])
            p=initial['prefix_calls']
            n=row['continuation_calls']
            check(row.get('evidence_kind')==kind and all(row[k]==initial[k] for k in
                  ['id','condition','prefix_calls','remaining_calls']) and row['arm']==arm and
                  row['initial_state_sha256']==initial['state_sha256'],'Mismatched model, state, or order')
            check(type(n) is int and row['calls']==n+p and len(row['messages'])==m+2*n and
                  row['messages'][:m]==initial['messages'] and row['events'][:p]==initial['events']
                  and row['total_tokens']==row['input_tokens']+row['generated_tokens'],'Costs or prefix differ')
            check_stop(row,initial['remaining_calls'],n)
            ep=restore(executor,initial)
            for i in range(m,len(row['messages']),2):
                msg,tool=row['messages'][i:i+2]
                check(not ep.done and set(msg)=={'role','content'} and msg['role']=='assistant','Malformed assistant call')
                obs=execute_response(ep,msg['content'])
                check(tool=={'role':'tool','content':compact(obs)},'Tool response differs')
            check(ep.events==row['events'] and ep.prediction==row['prediction'] and
                  sum(not e['observation']['ok'] for e in ep.events[p:])==row['invalid_calls'],
                  'Replay, costs or submitted answer differ')


def reuse(row):
    """Successful answer path uses prefix, but the extra successful action is absent."""
    k=row['prefix_calls']-1
    events=row['events']
    if row['condition']!=D or not events[k]['observation']['ok']:
        return None
    if row['prediction'] is None:
        return False
    check(events[-1]['tool']=='finish' and events[-1]['observation']['ok'],'Missing finish')
    graph={x['observation']['handle']:x['arguments']['dependencies'] for x in events
           if x['tool']=='step' and x['observation']['ok']}
    todo=[events[-1]['arguments']['answer_handle']]
    seen=set()
    while todo:
        h=todo.pop()
        if h not in seen:
            seen.add(h)
            todo.extend(graph[h])
    return k not in seen and any(h<k for h in seen)


def paired(questions,high,low):
    check(len(questions)>0 and len({q['id'] for q in questions})==len(questions),'No unique question cohort')
    vectors=[]
    for q in questions:
        def delta(h):
            return sum(q['correct'][f'{high}_{s}'][h]-q['correct'][f'{low}_{s}'][h] for s in SEEDS)/2
        d,n=delta(D),delta(N)
        vectors.append((d,n,d-n))
    rng=random.Random(RNG)
    boot=[[],[],[]]
    for _ in range(5000):
        draw=rng.choices(vectors,k=len(vectors))
        for i in range(3):
            boot[i].append(sum(v[i] for v in draw)*100/len(draw))
    result={}
    for i,label in enumerate((D,N,'D_minus_N')):
        differences=[v[i] for v in vectors]
        sorted_boot=sorted(boot[i])
        ci=[percentile(sorted_boot,f) for f in (.025,.975)]
        result[label]=dict(delta_pp=100*sum(differences)/len(differences),ci95_pp=ci)
        if label!= 'D_minus_N':
            changes={}
            for s in SEEDS:
                counts=Counter(q['correct'][f'{high}_{s}'][label]-q['correct'][f'{low}_{s}'][label] for q in questions)
                changes[s]=dict(wins=counts[1],losses=counts[-1],ties=counts[0],
                                delta_pp=(counts[1]-counts[-1])*100/len(questions))
            result[label]['seeds']=changes
    return result


def decision(primary):
    lo,hi=primary['ci95_pp']
    points=[primary['seeds'][s]['delta_pp'] for s in SEEDS]
    if lo>0 and min(points)>0:
        return 'C_over_E_on_D'
    if hi<0 and max(points)<0:
        return 'E_over_C_on_D'
    return 'inconclusive_not_equivalence'


def summarize(states,predictions,gold,comparator=compare_answers):
    """Caller must verify complete bound outputs and replay before opening gold."""
    lookup={row['id']:row['answer'] for row in gold}
    check(len(lookup)==len(gold) and set(predictions)==set(ARMS) and states,'Incomplete inputs')
    check(all([(x['id'],x['condition']) for x in rows]==[(s['id'],s['condition']) for s in states]
              for rows in predictions.values()),'Arm coverage differs')
    rows=[]
    stats={arm:{h:Counter() for h in (N,D)} for arm in ARMS}
    for i in range(0,len(states),2):
        q=states[i]['id']
        correct={arm:{} for arm in ARMS}
        for arm,values in predictions.items():
            for j,h in enumerate((N,D)):
                r=values[i+j]
                check(r['id']==q and r['condition']==h,'Unpaired states')
                yes=int(comparator(lookup[q],r['prediction']))
                correct[arm][h]=yes
                cell=stats[arm][h]
                cell.update(rows=1,correct=yes,finished=int(r['prediction'] is not None))
                cell.update({c:r[c] for c in COST})
                u=reuse(r)
                if u is not None:
                    cell.update(executable_D=1,correct_reuse=int(yes and u))
        rows.append(dict(id=q,correct=correct))
    results={a+'-'+b:paired(rows,a,b) for a,b in [('C','E'),('C','A'),('E','A')]}
    return dict(questions=len(rows),continuations=len(states)*len(ARMS),arms=stats,contrasts=results,
                primary='C-E.divergent',decision=decision(results['C-E'][D]),unit='question',
                conditional_on='these checkpoints and eligible I failures',resamples=5000,seed=RNG),rows
