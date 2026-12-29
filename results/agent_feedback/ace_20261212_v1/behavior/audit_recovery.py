"""事后行为诊断。Python 3.10+，在项目根目录运行，或将项目根路径作为第一个参数传入。
仅使用标准库读取冻结数据，输出汇总到标准输出。复用原答案评分，不加载模型或执行原项目代码。
"""
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else '.').resolve()
BASE = Path('results/agent_feedback/rebuild_20261130_v2')
FINAL = BASE / 'same_state_final_20261202_v3'
TRAIN = Path('data/agent_feedback/recovery.recovery.jsonl')
GOLD = Path('data/agent_feedback/same_state_v1/pool.gold.jsonl')
STATES = BASE / 'same_state_recheck_v1/cohort.states.jsonl'
SCORES = FINAL / 'analysis/question_results.private.jsonl'
ARMS = ('A_20261003', 'C_20261003', 'A_20261004', 'C_20261004')
N, D = 'clean', 'divergent'
EXPECTED = {
    TRAIN: '291924523abce59dd5579a265c7574cdf8499af7487066594fe55f66e979df88',
    GOLD: '24e27bd49e1e50e9fda659d9045925290de47221c62f47b318fbfc26a7fadc74',
    STATES: '1fa9d24cc0b4a1bbc77213eb5f783120548a1efa0544027bb117699683e0ff55',
    SCORES: '7c6f31750696cfacf49ff9b6c7a007694a6a30273d7a29358d9e815c58471eec',
    FINAL / 'A_20261003.jsonl': 'a61d5aaed4dfcb4d641825bc9634f2524eb62c0c07014c4ea02176c2af2be128',
    FINAL / 'A_20261004.jsonl': '9dab339be41185e866a22484a398c0b7bc03ccd92c9d9c273cd9022b1c624d9f',
    FINAL / 'C_20261003.jsonl': 'ea654fe43d8c854e778823e6a72b279d5c04496a1e4206d671405f6d96b232bd',
    FINAL / 'C_20261004.jsonl': '782c5ef84525a800dd5561556949875cc132d471616c652010cf8c8cdbedf000',
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path):
    data = (ROOT / path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == EXPECTED[path], f'File changed: {path}')
    for line in data.splitlines():
        yield json.loads(line)


def keyed(path, count, by_state=False):
    result = {}
    for row in rows(path):
        key = (row['id'], row['condition']) if by_state else row['id']
        require(key not in result, 'Duplicate key')
        result[key] = row
    require(len(result) == count, 'Unexpected row count')
    return result


def mapping_check():
    counts = collections.Counter()
    for row in keyed(TRAIN, 418).values():
        k = row['selection']['shared_prefix_calls']
        added = int(row['events'][k]['observation']['ok'])
        m = row['reference_handle_map']
        expect = {str(i): i + added * int(i >= k) for i in range(len(m))}
        require(m == expect, 'Mapping differs from single-insertion rule')
        counts['shifted' if added else 'unchanged'] += 1
    return dict(counts)


def expression(a, prior):
    # 按依赖的原有顺序组合子表达式，比较函数与字面参数，不比较编号本身。
    return (a['function'], tuple(a['inputs']), tuple(prior[h] for h in a['dependencies']))


def reference(program, k, offset):
    expr = []
    target = []
    for i, a in enumerate(program):
        expr.append(expression(a, expr))
        if i >= k:
            dep = [h + offset * int(h >= k) for h in a['dependencies']]
            target.append(('step', dict(a, dependencies=dep)))
    end = len(program) - 1
    target.append(('finish', {'answer_handle': end + offset * int(end >= k)}))
    return expr[-1], target


def provenance(events, k):
    # 只跟踪真实成功调用的显式数据依赖。没有引用并不能说明生成时未阅读观察。
    graph, expr, tags = [], [], []
    end = None
    for i, event in enumerate(events):
        obs, a = event['observation'], event['arguments']
        if not obs['ok']:
            continue
        if event['tool'] == 'finish':
            require(i == len(events) - 1, 'Unexpected finish')
            end = a['answer_handle']
            continue
        h = len(graph)
        require(event['tool'] == 'step' and obs['handle'] == h, 'Unexpected handle')
        deps = a['dependencies']
        require(all(0 <= v < h for v in deps), 'Forward dependency')
        expr.append(expression(a, expr))
        graph.append(deps)
        tag = 1 if h < k else 2 if h == k else 0
        for v in deps:
            tag |= tags[v]
        tags.append(tag)
    require(end is not None and 0 <= end < len(graph), 'Correct answer lacks finish')
    # 从最终提交反向回溯，与前向标记交叉验证。
    stack, seen = [end], set()
    while stack:
        h = stack.pop()
        if h not in seen:
            seen.add(h)
            stack.extend(graph[h])
    prefix = any(h < k for h in seen)
    uses_extra = k in seen
    require(tags[end] == int(prefix) + 2 * int(uses_extra), 'Dependency audit failed')
    group = 'uses_extra' if uses_extra else 'uses_prefix_only' if prefix else 'neither'
    return group, expr[end]


def contrast(pairs):
    # 以题为单位同时保留两个续训种子。探索性区间，不作多重检验校正。
    changes = [(v[1] - v[0] + v[3] - v[2]) / 2 for v in pairs]
    n = len(changes)
    rng = random.Random(20261212)
    boot = sorted(100 * sum(rng.choices(changes, k=n)) / n for _ in range(5000))

    def q(p):
        z = (len(boot) - 1) * p
        i = int(z)
        return round(boot[i] + (z - i) * (boot[i + 1] - boot[i]), 3)

    return dict(questions=n, delta_pp=round(100 * sum(changes) / n, 3),
                exploratory_ci95_pp=[q(.025), q(.975)],
                A_unique_any=sum(bool(x[0] or x[2]) for x in pairs),
                C_unique_any=sum(bool(x[1] or x[3]) for x in pairs),
                A_both=sum(bool(x[0] and x[2]) for x in pairs),
                C_both=sum(bool(x[1] and x[3]) for x in pairs))


def main():
    gold = keyed(GOLD, 2400)
    states = keyed(STATES, 714, True)
    scores = keyed(SCORES, 357)
    require(set(states) == {(qid, cond) for qid in scores for cond in (N, D)}, 'State set')
    result = {'posthoc': True, 'training_pairs': mapping_check(), 'models': {}}
    checks = collections.defaultdict(lambda: collections.defaultdict(list))
    for arm in ARMS:
        totals = {key: collections.Counter() for key in [N, D, 'accepted_D']}
        data = keyed(FINAL / f'{arm}.jsonl', 714, True)
        require(set(data) == set(states), 'Different cohort')
        for qid in sorted(scores):
            program = gold[qid]['program']
            clean = states[qid, N]['events']
            deviated = states[qid, D]['events']
            k = len(clean)
            require(k > 0 and deviated[:-1] == clean, 'Unpaired prefix')
            for i, ev in enumerate(clean):
                require(ev['tool'] == 'step' and ev['arguments'] == program[i]
                        and ev['observation']['ok'] and ev['observation']['handle'] == i, 'Prefix')
            usable = deviated[-1]['observation']['ok']
            if usable:
                require(deviated[-1]['observation']['handle'] == k, 'Extra handle')
            for cond in (N, D):
                initial, pred = states[qid, cond], data[qid, cond]
                p = len(initial['events'])
                events = pred['events']
                require(pred['arm'] == arm and pred['initial_state_sha256'] == initial['state_sha256']
                        and pred['prefix_calls'] == p and events[:p] == initial['events'], 'State identity')
                ok = bool(scores[qid]['correct'][arm][cond])
                ref_expr, target = reference(program, k, int(cond == D and usable))
                suffix = events[p:]
                matches = (all(ev['observation']['ok'] for ev in suffix)
                           and [(ev['tool'], ev['arguments']) for ev in suffix] == target)
                stat = totals[cond]
                stat.update(rows=1, correct=int(ok), exact_actions=int(matches),
                            exact_and_correct=int(matches and ok))
                checks['exact_and_correct_' + cond][qid].append(int(matches and ok))
                if cond != D or not usable:
                    continue
                sub = totals['accepted_D']
                sub.update(rows=1, correct=int(ok))
                reuse = strict = False
                if ok:
                    group, actual_expr = provenance(events, k)
                    sub[group] += 1
                    reuse = group == 'uses_prefix_only'
                    strict = reuse and actual_expr == ref_expr
                sub.update(reuse_correct=int(reuse), reuse_correct_ref_expr=int(strict))
                checks['reuse_correct'][qid].append(int(reuse))
                checks['reuse_correct_ref_expr'][qid].append(int(strict))
        result['models'][arm] = totals
    result['paired'] = {key: contrast([rows_by_id[q] for q in sorted(rows_by_id)])
                        for key, rows_by_id in checks.items()}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
