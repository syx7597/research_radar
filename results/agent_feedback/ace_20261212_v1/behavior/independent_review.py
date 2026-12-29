"""AI 复核脚本，Python 3.10+ 标准库。参数是项目根目录，默认只输出汇总。
不调用原分析程序、模型、工具执行器或服务器。--public-only 可略过来源表结构核对。
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import random
import statistics
from collections import Counter
from pathlib import Path

R = Path('results/agent_feedback/rebuild_20261130_v2')
F = R / 'same_state_final_20261202_v3'
FILES = {
    'clean_pairs': ('data/agent_feedback/recovery.clean.jsonl','397f59576605643e3a360333d7dfa88f319f00b7e0c296e9f02f416c75355961'),
    'training': ('data/agent_feedback/recovery.recovery.jsonl','291924523abce59dd5579a265c7574cdf8499af7487066594fe55f66e979df88'),
    'pool': ('data/agent_feedback/same_state_v1/pool.gold.jsonl','24e27bd49e1e50e9fda659d9045925290de47221c62f47b318fbfc26a7fadc74'),
    'states': (R/'same_state_recheck_v1/cohort.states.jsonl','1fa9d24cc0b4a1bbc77213eb5f783120548a1efa0544027bb117699683e0ff55'),
    'scores': (F/'analysis/question_results.private.jsonl','7c6f31750696cfacf49ff9b6c7a007694a6a30273d7a29358d9e815c58471eec'),
    'A1': (F/'A_20261003.jsonl','a61d5aaed4dfcb4d641825bc9634f2524eb62c0c07014c4ea02176c2af2be128'),
    'A2': (F/'A_20261004.jsonl','9dab339be41185e866a22484a398c0b7bc03ccd92c9d9c273cd9022b1c624d9f'),
    'C1': (F/'C_20261003.jsonl','ea654fe43d8c854e778823e6a72b279d5c04496a1e4206d671405f6d96b232bd'),
    'C2': (F/'C_20261004.jsonl','782c5ef84525a800dd5561556949875cc132d471616c652010cf8c8cdbedf000')
}
ARMS = ['A1','C1','A2','C2']
STATES = ['clean','divergent']


def require(test, msg):
    if not test:
        raise ValueError(msg)


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def stream(root, name):
    path, fingerprint = FILES[name]
    buf = (root/path).read_bytes()
    require(sha(buf) == fingerprint, f'输入指纹不符 {path}')
    for line in io.BytesIO(buf):
        yield json.loads(line)


def answer_ok(ref, answer):
    # 依据 KQA Pro 比较器规则独立重写数值、日期和年份比较。原项目评分仅供事后核对。
    if answer is None:
        return False
    def normalize(x):
        try:
            word, *rest = x.split()
            num = float(word)
            integer = int(num)
            return ' '.join([str(integer if num-integer < 1e-5 else num)] + rest)
        except (ValueError, OverflowError):
            return x
    def as_date(x):
        if x.count('-') == 2:
            d = dt.date(*(int(p) for p in x.split('-')))
            return d.year, d
        return int(x), None
    a,b = normalize(str(ref)),normalize(str(answer))
    if a == b:
        return True
    try:
        y1,d1 = as_date(a)
        y2,d2 = as_date(b)
        return y1 == y2 and (d1 is None or d2 is None or d1 == d2)
    except (ValueError,OverflowError):
        return False


def remove_one(events, skip):
    """反向去插入。移掉分歧调用，再以剩余成功调用的顺序标号。若引用被移除的编号则无法复原。"""
    numbers, kept, end = {}, [], None
    for i, e in enumerate(events):
        if i == skip:
            continue
        info, args = e['observation'], e['arguments']
        if not info['ok'] or end is not None:
            return None
        if e['tool'] == 'finish':
            if set(args) != {'answer_handle'}:
                return None
            end = numbers.get(args['answer_handle'], -1)
        elif e['tool'] == 'step':
            rewritten = [numbers.get(h, -1) for h in args['dependencies']]
            if -1 in rewritten:
                return None
            numbers[info['handle']] = len(kept)
            kept.append({**args,'dependencies':rewritten})
        else:
            return None
    if end != len(kept)-1:
        return None
    return kept


def check_training(root):
    hist = Counter()
    unique = set()
    for c,d in zip(stream(root,'clean_pairs'),stream(root,'training'),strict=True):
        require(c['id'] == d['id'] and c['pair_id'] == d['pair_id'] and d['id'] not in unique, '训练题配对')
        unique.add(d['id'])
        i = d['selection']['shared_prefix_calls']
        a,b = c['events'],d['events']
        require(a[:i] == b[:i] and len(b) == len(a)+1 and b[i]['tool']=='step', '新增调用位置')
        require(c['correct'] and d['correct'] and c['prediction']==d['prediction'],'训练末值')
        without = b[:i]+b[i+1:]
        obs = [x['observation']['handle'] for x in b if x['observation']['ok'] and x['tool']=='step']
        require(obs == list(range(len(obs))), '训练编号')
        actual = {str(x['observation']['handle']):y['observation']['handle'] for x,y in zip(a[:-1],without[:-1])}
        require(actual==d['reference_handle_map'],'训练映射')
        restored=remove_one(b,i)
        require(restored is not None and restored==remove_one(a,None),'训练后缀未复原')
        hist['insert_accepted' if b[i]['observation']['ok'] else 'insert_rejected'] += 1
    require(len(unique)==418,'训练样本数量')
    return dict(hist)


def fingerprint(program, answer_index, masked=()):
    """Merkle 表达式指纹。用占位符替换节点，末值指纹是否变化揭示显式依赖。"""
    seq = []
    for i, a in enumerate(program):
        if i in masked:
            seq.append(f'masked-{i}')
        else:
            require(all(0<=h<i for h in a['dependencies']),'非因果依赖')
            key = [a['function'], a['inputs'], [seq[h] for h in a['dependencies']]]
            seq.append(sha(json.dumps(key,ensure_ascii=False).encode('utf-8')))
    return seq[answer_index]


def inspect(events, cut, ref):
    calls = []
    for e in events:
        if e['tool']=='step' and e['observation']['ok']:
            require(len(calls)==e['observation']['handle'],'轨迹编号')
            calls.append(e['arguments'])
    end = events[-1]['arguments']['answer_handle']
    require(0 <= end < len(calls),'终止引用')
    original = fingerprint(calls,end)
    prefix = original != fingerprint(calls,end,range(cut))
    extra = original != fingerprint(calls,end,[cut])
    same = original == fingerprint(ref,-1)
    non_global = [i for i in range(cut) if calls[i]['function'] != 'FindAll']
    used_non_global = original != fingerprint(calls,end,non_global)
    return ('both' if prefix else 'extra') if extra else ('prefix' if prefix else 'neither'),same,used_non_global


def evaluate(root):
    pool = {x['id']:x for x in stream(root,'pool')}
    require(len(pool)==2400, '候选数')
    histories = list(stream(root,'states'))
    require(len(histories)==714,'状态数')
    paired,accept = {},set()
    for n,d in zip(histories[::2],histories[1::2],strict=True):
        q = n['id']
        require(q==d['id'] and q not in paired and [n['condition'],d['condition']]==STATES, '配对次序')
        a,b = n['events'],d['events']
        require(a and b[:-1]==a and b[-1]['tool']=='step', '状态前缀')
        for i,e in enumerate(a):
            require(e['observation']['ok'] and e['observation']['handle']==i and e['tool']=='step'
                    and e['arguments']==pool[q]['program'][i], '参考与前缀不符')
        if b[-1]['observation']['ok']:
            require(b[-1]['observation']['handle']==len(a),'新增结果编号')
            accept.add(q)
        paired[q] = len(a)
    cases = {}
    for arm in ARMS:
        long_name = Path(FILES[arm][0]).stem
        for s,out in zip(histories,stream(root,arm),strict=True):
            q,cond = s['id'],s['condition']
            ev = out['events']
            k = paired[q]
            require(q == out['id'] and cond==out['condition'] and out['arm']==long_name,'轨迹排序')
            require(s['state_sha256']==out['initial_state_sha256'] and s['prefix_calls']==out['prefix_calls']==len(s['events'])
                    and s['events']==ev[:len(s['events'])] and s['messages']==out['messages'][:len(s['messages'])], '状态不符')
            require(out['calls']==len(ev)==s['prefix_calls']+out['continuation_calls']
                    and out['continuation_calls']<=s['remaining_calls']==out['remaining_calls']
                    and out['generated_tokens']<=s['remaining_generated_tokens'],'预算')
            finished = [j for j,e in enumerate(ev) if e['tool']=='finish' and e['observation']['ok']]
            answer = None
            if finished:
                require(finished==[len(ev)-1], '提交位置')
                answer = ev[-1]['observation']['answer']
            require(answer==out['prediction'], '原输出与提交不符')
            ref = pool[q]
            right = answer_ok(ref['answer'],answer)
            require(right==(answer==ref['answer']), '字面相等与规范比较存在差异，请另计')
            exact = remove_one(ev,None if cond=='clean' else k)==ref['program']
            group,same,non_global = None, False, False
            if cond=='divergent' and q in accept and finished:
                group,same,non_global = inspect(ev,k,ref['program'])
            cases[q,arm,cond] = dict(ok=right,exact=exact,finish=bool(finished),group=group,
                                      same=same, replay_shape=right and exact,
                                      has_specific=any(e['arguments']['function']!='FindAll' for e in ev[:k]),
                                      used_specific=non_global,
                                      reuse=right and group=='prefix', strict=right and group=='prefix' and same)
    saved = list(stream(root,'scores'))
    require(len(saved)==len(paired)==len({s['id'] for s in saved}),'评分覆盖')
    for row in saved:
        for arm in ARMS:
            for cond in STATES:
                require(cases[row['id'],arm,cond]['ok']==row['correct'][Path(FILES[arm][0]).stem][cond],'独立评分不符')
    return cases,sorted(paired),sorted(accept)


def interval(values,seed):
    """每题贡献取 2 倍的百分点比例。用原伪随机序列按题索引抽样，另卷积出穷举分布的精确分位点。"""
    n = len(values)
    rng = random.Random(seed)
    sampled = (sum(values[int(rng.random()*n)] for _ in range(n)) for _ in range(5000))
    qs = statistics.quantiles(sampled, n=40, method='inclusive')
    def pp(v):
        return round(50*v/n,3)
    counts = Counter(values)
    low = min(counts)
    max_index = max(counts)-low
    mass = [1]
    for _ in range(n):
        next_mass = [0]*(len(mass)+max_index)
        for v,count in counts.items():
            for i,m in enumerate(mass):
                next_mass[i+v-low] += count*m
        mass = next_mass
    require(sum(mass)==n**n,'概率质量')
    def quantile(k):
        threshold = k*n**n
        accum = 0
        for i,m in enumerate(mass):
            accum += m
            if 40*accum >= threshold:
                return pp(i+n*low)
    return dict(n=n,delta_pp=pp(sum(values)),seeded_95_pp=[pp(qs[0]),pp(qs[-1])],
                exact_empirical_bootstrap_95_pp=[quantile(1),quantile(39)])


def aggregate(cases,all_ids,accepted):
    report = {}
    for arm in ARMS:
        item = {}
        for cond in STATES:
            rows=[cases[q,arm,cond] for q in all_ids]
            item[cond]={k:sum(x[k] for x in rows) for k in ('ok','finish','exact','replay_shape')}
        rows=[cases[q,arm,'divergent'] for q in accepted]
        bins={}
        for group in ('prefix','both','extra','neither'):
            sub=[s for s in rows if s['group']==group]
            bins[group]={'submitted':len(sub),'right':sum(s['ok'] for s in sub),
                         'right_and_same_expr':sum(s['same'] and s['ok'] for s in sub)}
        item['accepted_divergent']=bins
        specific=[r for r in rows if r['has_specific']]
        retained=[r for r in specific if r['group']=='prefix' and r['used_specific'] and r['ok']]
        item['prefix_not_only_FindAll']={'eligible':len(specific),'right_reuse':len(retained),
                                         'right_reuse_and_same_expr':sum(r['same'] for r in retained)}
        report[arm]=item
    contrasts={}
    for key,cond in [('reuse','divergent'),('strict','divergent'),('replay_shape','divergent'),('replay_shape','clean'),
                     ('ok','divergent'),('ok','clean'),('interaction','both')]:
        ids=accepted if key in ('reuse','strict') else all_ids
        if key=='interaction':
            table=[[int(cases[q,a,'divergent']['ok'])-int(cases[q,a,'clean']['ok']) for a in ARMS] for q in ids]
        else:
            table=[[int(cases[q,a,cond][key]) for a in ARMS] for q in ids]
        diff=[row[1]+row[3]-row[0]-row[2] for row in table]
        stats=interval(diff,20261212)
        if key not in ('ok','interaction'):
            for i,arm in enumerate('AC'):
                stats[arm+'_any']=sum(bool(row[i] or row[i+2]) for row in table)
                stats[arm+'_both']=sum(bool(row[i] and row[i+2]) for row in table)
        else:
            # 这里是独立抽样次序，主实验原方案按向量分层排序。精确分位点均与题序无关。
            stats.pop('seeded_95_pp')
        contrasts[key+'_'+cond]=stats
    return report,contrasts


def forms(root):
    """只比对空表与封存材料指纹、题号及填写状态。不会读取来源正文或展开参考答案。"""
    def read(rel):
        return json.loads((root/rel).read_bytes())
    old=read('artifacts/thesis_direction_review/radar_source_review_20261113/summary.safe.json')
    new=read('results/radar_domain/human_review_20261209/preparation.json')
    mech=read('results/radar_domain/mechanism_20261209_v1/human_review_preparation.json')
    seal=read('data/radar_domain_recovery_v2/source_reaudit_20261130/seal.json')
    parent='data/radar_sources_v2/external_review_v2_20261104/blank_responses.csv'
    sheets=[('old24',{'path':parent,'sha256':old['files_sha256'][parent]},1),
            ('basic24',new['outputs']['basic24_blank.csv'],3),
            ('composition12',new['outputs']['composition12_blank.csv'],3),
            ('mechanism21',next(o for o in mech['outputs'] if o['path'].endswith('/blank.csv')),5)]
    recorded={}
    groups=[]
    for key,sheet,cut in sheets:
        content=(root/sheet['path']).read_bytes()
        reader=csv.reader(io.StringIO(content.decode('utf-8-sig')))
        fields=next(reader)
        keys,parents=set(),set()
        touched=0
        for row in reader:
            require(len(row)==len(fields) and row[0] and row[0] not in keys,'空表标识')
            keys.add(row[0])
            parents.add(row[1] if key=='mechanism21' else row[0])
            touched+=int(any(x.strip() for x in row[cut:]))
        groups.append(parents)
        recorded[key]={'rows':len(keys),'hash_matches_manifest':sha(content)==sheet['sha256'],
                       'review_columns':len(fields)-cut,'rows_with_any_review_entry':touched}
    responses='data/radar_sources_v2/independent_review_20261113/independent_answers.json'
    recorded['archived_ai_answers_hash_match']={
        'older':sha((root/responses).read_bytes())==old['files_sha256'][responses],
        'final':sha((root/seal['independent_answers_path']).read_bytes())==seal['independent_answers_sha256']}
    recorded['mechanism_parent_intersection']={k:len(groups[3]&groups[i]) for i,k in enumerate(['old24','basic24','composition12'])}
    return recorded


def examples(cases):
    # 目的抽样。只输出已评测例子的结构判定，不输出问题正文或参考答案。
    result={}
    for q in ('10398','1535','15500','79581','12632','21116','61094','68646','13121'):
        ident='train:'+q
        def label(r):
            if not r['finish']:
                return 'unfinished'
            if r['replay_shape']:
                return 'correct/exact'
            return '/'.join(['correct' if r['ok'] else 'wrong', r['group'],
                             'same' if r['same'] else 'different'])
        result[ident]=[label(cases[ident,a,'divergent']) for a in ARMS]
    return {'order':ARMS,'divergent':result}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('--public-only',action='store_true')
    args=parser.parse_args()
    root=args.project.resolve()
    training=check_training(root)
    cases,all_ids,accepted=evaluate(root)
    counts,contrasts=aggregate(cases,all_ids,accepted)
    report={'reviewer':'AI, independent implementation, no human annotation',
            'design':'retrospective; question-paired bootstrap; percentile, 5000 draws, seed 20261212 for exploratory results; exact empirical quantiles via convolution',
            'files_SHA256_checked_public':len(FILES),'training':training,'pairs':len(all_ids),'accepted':len(accepted),
            'scores_recomputed_and_matched':len(cases),'models':counts,'contrasts':contrasts,'reviewed_examples':examples(cases)}
    if not args.public_only:
        report['source_review_metadata_only']=forms(root)
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
