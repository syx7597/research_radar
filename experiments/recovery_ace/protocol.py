"""Fixed methodology and new component-disjoint KQA pool. No training or evaluation."""
import hashlib
import json
from pathlib import Path
import random

from experiments.agent_feedback.rebuilt_public_runs import write_new
from experiments.condition_consistency.prepare_data import EXPECTED_SHA256, make_splits, sha256
from . import training

ROOT = Path('data/ace_20261212_v1')
RESULTS = Path('results/agent_feedback/ace_20261212_v1')
POOL = ROOT / 'pool'
QUESTIONS, GOLD = POOL/'pool.questions.jsonl', POOL/'pool.gold.jsonl'
DESIGN = RESULTS/'protocol.json'
MANIFEST = RESULTS/'pool_manifest.json'
HISTORY = {
 'results/condition_consistency/data_check/split_manifest.json':'2b20ba5a1eddaf20a24315310d5e1b67a2076d32066f33755842a5a366044633',
 'results/condition_consistency/query_repair/split_manifest.json':'0532e0c1280e80466512f5f31cb9078b43bfe4d86847f899dc672c0e06429220',
 'results/agent_feedback/split_manifest.json':'0b13cebc19ad368dbe124ae3ba5c498666367f3c766bdf97755ab0dc7c79fc60',
 'results/agent_feedback/same_state_v1/pool_manifest.json':'81d6ffc88cb1f6400db0a307330eddad6d30d3bb800e619355805b4730fc5e84'}
SEEDS = (20261003, 20261004)
ARMS = tuple(f"{a}_{s}" for a in 'ACE' for s in SEEDS)
SIZE = 2000
CAP = 300
RNG = 20261212
DESIGN_SPEC = dict(
 version='ACE_20261212_v1', backend='Qwen2.5-3B-Instruct / LoRA / KoPL', source='KQA Pro train only',
 freeze_stage='before new pool selection, model outcomes unknown', candidate_size=SIZE,
 exclude='official validation exact duplicates and 12900 earlier components', seed=RNG,
 intervention='E replaces each accepted first divergence by replay of last shared action. Four rejected retained.',
 paired_control='C and E have equal target sequences after masking. Input lengths may differ.',
 E_sha256=training.E_SHA256, arms=list(ARMS), shared_initial='rebuild_20261130_v2/I',
 collection='reconstructed I only, batch 8, ordered halves of 1000', eligibility='original same_state_cohort v1',
 include='first min(eligible,300) pairs in frozen order, both N and D; all exclusions logged',
 empty_policy='report nonestimable, no additional draw', answer_metric='official whether_equal; non-submission counts as wrong',
 primary='D accuracy C minus E, percentage points; both seed differences averaged within each question',
 secondary=['N C-E','D-N interaction','C-A and E-A by state','correct paths using prefix without extra handle',
            'completion','invalid calls','prefill and generation tokens','seed-wise wins and losses'],
 inference=dict(resume_batch=1,total_turns=24,remaining_turns='23 - successful prefix length',
                new_tokens=2048,per_turn=192,context=8192,greedy=True),
 bootstrap=dict(seed=RNG,replicates=5000,unit='question with both seeds and conditions',interval='percentile 95%'),
 decision='lower bound > 0 and both seeds positive: evidence for C over E; upper bound < 0 and both negative: evidence for E; otherwise inconclusive; no equivalence claim',
 accounting=dict(project_hours=72,round_hours=18,training_seeds=list(SEEDS)),
 stopping='no outcome-based changes or added seeds; no scoring partial runs; no use of new results to select arms',
 limitations=['conditional on reconstructed I failure and eligibility','one model and one benchmark',
              'repetition is a particular redundant action, not all synthetic perturbations'])
def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def choose(eligible, used, count=SIZE, seed=RNG):
    available=set(eligible)
    check(len(available)==len(eligible) and used <= available, 'Components differ')
    candidates=sorted(available-used)
    check(len(candidates)>=count>0, 'Insufficient independent candidates')
    random.Random(seed).shuffle(candidates)
    return candidates[:count]


def history_ids():
    training.checked(HISTORY)
    pilot, repair, agent, oldpool = [load(p) for p in HISTORY]
    used={i for s in pilot['splits'].values() for i in s['indices']}
    for m in (repair,agent):
        used.update(int(i.split(':')[1]) for s in m['splits'].values() for i in s['ids'])
    extra={int(i.split(':')[1]) for i in oldpool['ids']}
    check(len(used)==10500 and len(extra)==2400 and used.isdisjoint(extra),'Historical IDs changed')
    return used|extra,pilot


def freeze():
    check(Path.cwd()==training.ROOT and not POOL.exists() and not MANIFEST.exists(), 'Fresh project pool required')
    training.validate_data(ROOT/'training',training.inputs())
    if not DESIGN.exists():
        write_new(DESIGN,DESIGN_SPEC)
    check(load(DESIGN)==DESIGN_SPEC,'Do not change registered design')
    used,pilot=history_ids()
    db=Path('datasets/kqa_pro')
    training.checked({db/name:h for name,h in EXPECTED_SHA256.items()})
    raw=load(db/'train.json')
    n=pilot['deduplication']['eligible_component_representatives']
    reps,info=make_splits(raw,load(db/'val.json'),pilot['seed'],{'all':n})
    check(len(reps['all'])==94177 and info['eligible_component_representatives']==n,'Source vocabulary changed')
    ix=choose(reps['all'],used)
    POOL.mkdir(mode=0o700,parents=True,exist_ok=False)
    gold=[{'id':f'train:{i}',**{k:raw[i][k] for k in ('question','program','answer')}} for i in ix]
    qs=[{'id':r['id'],'question':r['question']} for r in gold]
    write_new(QUESTIONS,qs,jsonl=True)
    write_new(GOLD,gold,jsonl=True)
    write_new(MANIFEST,dict(version=DESIGN_SPEC['version'],protocol_sha256=sha256(DESIGN),
            builder_sha256=sha256(__file__),historical_manifests=HISTORY,source_hashes=EXPECTED_SHA256,
            reported_groups=info,exclude_count=len(used),candidate_count=n-len(used),sample_size=len(ix),
            historical_overlap=len(used&set(ix)),id_sequence_sha256=hashlib.sha256(json.dumps(ix).encode()).hexdigest(),
            questions_sha256=sha256(QUESTIONS),gold_sha256=sha256(GOLD),
            references='copied only, never used as model inputs',subset_scoring_permitted=False))
    print('Frozen',len(ix),'questions. Historical overlap:',len(used&set(ix)))


def verify_pool():
    report=load(MANIFEST)
    check(load(DESIGN)==DESIGN_SPEC and report['protocol_sha256']==sha256(DESIGN)
          and report['builder_sha256']==sha256(__file__) and report['sample_size']==SIZE
          and report['historical_overlap']==0 and report['historical_manifests']==HISTORY
          and report['source_hashes']==EXPECTED_SHA256 and report['questions_sha256']==sha256(QUESTIONS),
          'Protocol or blind pool mismatch')
    used,_=history_ids()
    questions=[json.loads(l) for l in QUESTIONS.read_text().splitlines()]
    ix=[int(q['id'].split(':')[1]) for q in questions]
    check(all(set(q)=={'id','question'} and q['id']==f'train:{i}' for q,i in zip(questions,ix))
          and len(set(ix))==len(ix)==SIZE and used.isdisjoint(ix)
          and hashlib.sha256(json.dumps(ix).encode()).hexdigest()==report['id_sequence_sha256'],
          'Bad question order or label leak')
    return report


if __name__=='__main__':
    freeze()
