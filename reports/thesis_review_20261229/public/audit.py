"""Read-only review from repository root. No training or model execution."""
from collections import Counter, defaultdict
from pathlib import Path
import json,sys,itertools,hashlib,random
sys.path.insert(0,str(Path.cwd()))
from experiments.condition_consistency.executor import compare_answers
def read(p):
 with Path(p).open() as f:
  for l in f: yield json.loads(l)
def node(step,expr):
 deps=step["dependencies"]
 assert all(type(d)==int and 0<=d<len(expr) for d in deps)
 return step['function'],tuple(step['inputs']),tuple(expr[d] for d in deps)
def root(p):
 expr=[]
 for s in p:expr.append(node(s,expr))
 return expr[-1]
def analyze(r,g):
 expr=[];from_history=[];from_common=[];final=None
 k=r.get('prefix_calls',0)
 common=k-int(r.get('condition')=='divergent')
 for i,e in enumerate(r['events']):
  if not e['observation']['ok']:continue
  if e['tool']=='step':
   assert e['observation']['handle']==len(expr)
   expr.append(node(e['arguments'],expr))
   deps=e['arguments']['dependencies']
   from_history.append(i<k or any(from_history[d] for d in deps))
   from_common.append(i<common or any(from_common[d] for d in deps))
  else:
   assert e['tool']=='finish' and i==len(r['events'])-1
   final=e['arguments']['answer_handle']
 assert (final is None)==(r['prediction'] is None)
 correct=int(compare_answers(g['answer'],r['prediction']))
 same=final is not None and expr[final]==root(g['program'])
 return dict(answer=correct,exact_and_answer=int(same and correct),exact_wrong=int(same and not correct),correct_no_history=int(correct and k and not from_history[final]),correct_with_common=int(correct and common>0 and from_common[final]),correct_with_history=int(correct and k and from_history[final]))
files=['data/agent_feedback/'+x+'.gold.jsonl' for x in ('train','dev','holdout','same_state_v1/pool')]+['data/ace_20261212_v1/pool/pool.gold.jsonl']
sets=[{x['id']:x for x in read(p)} for p in files]
assert [len(s) for s in sets]==[5000,500,2000,2400,2000]
coll={}
for x,y in itertools.combinations(range(5),2):
 def keys(i,which):return {json.dumps(row[which],sort_keys=True,ensure_ascii=False) for row in sets[i].values()}
 coll[f'{x} vs {y}']={w:len(keys(x,w)&keys(y,w)) for w in ['id','question','program']}
B=Path('results/agent_feedback/rebuild_20261130_v2')
raw=defaultdict(dict)
H={}
for typ,gi,n in [('full',2,2000),('s357',3,357),('s280',4,280)]:
 for a in ('AC' if gi==3 else 'ACE'):
  for s in (20261003,20261004):
   tag=f'{a}_{s}'
   if gi==2:
    ps=[B/'public_recheck_20261201_v1/predictions'/f'{tag}.jsonl'] if a!='E' else sorted(Path('data/ace_full_20261213_v1/predictions').glob(tag+'_part*.jsonl'))
   elif gi==3:ps=[B/'same_state_final_20261202_v3'/f'{tag}.jsonl']
   else:ps=sorted(Path('data/ace_20261212_v1/outputs').glob(tag+'_part*.jsonl'))
   for p in ps:
    H[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    for r in read(p):
     group=typ+'_'+r.get('condition','from_start')
     byid=raw[group].setdefault(tag,{})
     assert r['id'] not in byid
     byid[r['id']]=analyze(r,sets[gi][r['id']])
   assert len(byid)==n
counts={}
for group,byarm in raw.items():
 ids=set(next(iter(byarm.values())))
 assert all(set(x)==ids for x in byarm.values())
 counts[group]={}
 for tag,byid in byarm.items():
  counts[group][tag]={k:sum(r[k] for r in byid.values()) for k in next(iter(byid.values()))}
print('Overlaps:',coll)
for group,byarm in counts.items():
 print(group)
 for arm in sorted(byarm): print(arm,*byarm[arm].values())
assert len(raw)==5
for group,t in {
 'full_from_start':[1556,1595,1664,1676,1596,1578],
 's357_divergent':[14,15,142,140], 's357_clean':[110,125,173,168],
 's280_divergent':[17,20,108,113,25,28], 's280_clean':[96,97,127,126,97,100]}.items():
 assert [counts[group][a]['answer'] for a in sorted(counts[group])]==t
rep={'design':'Post hoc score review, two continuation seeds, existing predictions without model or executor replay. Recursively compare ordered root expression ignoring handle numbers and irrelevant calls. Equivalent alternative programs can mismatch.','files':files,'overlaps':coll,'outcomes':counts,'pins':H}
Path(__file__).with_name('audit.json').write_text(json.dumps(rep,indent=2)+'\n')
# Post-hoc robustness diagnostics only. All seed/condition differences are
# formed per question before resampling. No performance-based exclusion.
def qtile(xs, prob):
 x=(len(xs)-1)*prob
 i=int(x)
 return xs[i]+(xs[min(i+1,len(xs)-1)]-xs[i])*(x-i)
def diff(outcome, left, right):
 l,la=left; r,ra=right
 assert set(raw[l][la+'_20261003'])==set(raw[r][ra+'_20261003'])
 keys=sorted(raw[l][la+'_20261003'])
 def arm(g,a,s,k):return raw[g][f'{a}_{s}'][k][outcome]
 d=[[arm(l,la,s,k)-arm(r,ra,s,k) for k in keys] for s in (20261003,20261004)]
 v=[x+y for x,y in zip(*d)]
 n=len(v); rng=random.Random(20261229)
 # Each integer is a sum of two binary differences.
 z=sorted(sum(rng.choices(v,k=n))*50/n for _ in range(5000))
 return {'n':n,'delta_pp':sum(v)*50/n,'ci95_pp':[qtile(z,.025),qtile(z,.975)],'net_by_seed':[sum(x) for x in d]}
tests={}
for g,control in [('full_from_start','A'),('full_from_start','E'),('s357_divergent','A'),('s280_divergent','E'),('s280_clean','E')]:
 for metric in ['answer','exact_and_answer']+(['correct_with_history','correct_with_common'] if g.endswith('divergent') else []):
  label=f'{g}_C-{control}_{metric}'
  tests[label]=diff(metric,(g,'C'),(g,control))
rep.update(posthoc_contrasts=tests,bootstrap='Python random.choices with replacement, 5000 draws of questions preserving both seeds, sorted id, seed 20261229, interpolated percentiles; no multiplicity correction.',score_note='Correct uses existing KQA comparator and counts missing predictions as wrong. With history requires the answer root to contain a submitted dependency on any successful handoff result. With common requires such a link to a result in the common prefix. Exact checks operation, literal inputs, ordered recursive dependencies; handle indices and irrelevant calls are ignored.')
rep['gold_pins']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
rep['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
Path(__file__).with_name('audit.json').write_text(json.dumps(rep,indent=2)+'\n')
for k,d in tests.items():print(k,round(d['delta_pp'],4),[round(i,4) for i in d['ci95_pp']],d['net_by_seed'])
