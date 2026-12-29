"""Recalculate aggregates from anonymized rows and render an offline report."""
import hashlib
import json
import math
import statistics
from pathlib import Path

root=Path(__file__).resolve().parent
out=root/'run_v1'
data=json.loads((out/'summary.json').read_text())
assert hashlib.sha256((out/'rows.jsonl').read_bytes()).hexdigest()==data['rows_sha256']
assert hashlib.sha256((root/'PROTOCOL.md').read_bytes()).hexdigest()==data['preanalysis_sha256']
assert hashlib.sha256((root/'audit.py').read_bytes()).hexdigest()==data['script_sha256']
rows=list(map(json.loads,(out/'rows.jsonl').read_text().splitlines()))
n=len(rows)
assert n==len({r['qid'] for r in rows})==371
arms={'prefix':'共同前缀','ordered':'按序找回','dag':'依赖图复用'}
metrics={'calls':'追加调用','train_input':'完整训练序列','supervised':'受监督目标',
         'action_targets':'接续动作目标','done_targets':'Done. 目标','maximum_turn':'题内最长动作目标',
         'initial_prompt':'初始提示','reference_prefill_sum':'沿参考路径累计提示',
         'max_prompt_plus_target':'题内最大提示加目标'}
for r in rows:
    assert r['t']==4 and r['k']+5==r['handoff_calls']
    assert len({r[k]['prefix_ids_sha256'] for k in arms})==1
    assert len({r[k]['initial_prompt'] for k in arms})==1
    for key in arms:
        x=r[key]
        assert x['supervised']==x['done_targets']+x['action_targets']
        assert x['train_input']>=x['max_prompt_plus_target']>=x['initial_prompt']
        assert x['reference_prefill_sum']>=x['initial_prompt']
        assert x['action_targets']>=x['maximum_turn']
        valid=(x['calls']+r['handoff_calls']<=24 and x['action_targets']<=2048 and
               x['maximum_turn']<=192 and max(x['train_input'],x['max_prompt_plus_target'])<=8192)
        assert valid==x['passes']['joint']
for key in arms:
    for m in metrics:
        seq=[row[key][m] for row in rows]
        expected=data['arms'][key]['lengths'][m]
        assert sum(seq)==expected['total'] and sum(seq)/n==expected['mean']
        assert max(seq)==expected['max'] and statistics.median(seq)==expected['median']
        assert sorted(seq)[math.ceil(.95*n)-1]==expected['p95']
    for tag,v in data['arms'][key]['passed'].items():
        assert sum(x[key]['passes'][tag] for x in rows)==v
    if key=='dag':continue
    for m in metrics:
        gaps=[row[key][m]-row['dag'][m] for row in rows]
        measured=data['paired_deltas'][key+'_minus_dag'][m]
        assert sum(gaps)==measured['total_delta']
        assert sum(g>0 for g in gaps)==measured['reduced']
        assert sum(g<0 for g in gaps)==measured['increased']
        assert gaps.count(0)==measured['tied']
fmt=lambda k,m: data['arms'][k]['lengths'][m]
count=lambda k,m:fmt(k,m)['total']
pct=lambda k,m: data['paired_deltas'][k+'_minus_dag'][m]['pct_delta']
major='supervised'
body=['# 实际 Qwen 分词下的恢复目标长度与预算可行性','',
      '2026 年 12 月 12 日。补充检查使用既有 2,400 题候选池中，重建 I 在首次偏离后再执行 4 次调用仍可交接、且原回合精确重放通过的全部 371 道失败题。三种方法在相同历史上构造接续，不使用新候选池。','',
      f'**完整训练监督目标**从共同前缀法的 {count("prefix",major):,}、按序找回法的 {count("ordered",major):,} 个 token，降到依赖图复用的 {count("dag",major):,} 个，相对减少 {pct("prefix",major):.2f}% 和 {pct("ordered",major):.2f}%。既有历史仍保留在输入中，完整训练序列的相对降幅分别为 {pct("prefix","train_input"):.2f}% 和 {pct("ordered","train_input"):.2f}%。','',
      '## 各项预算通过题数','',
      '| 方法 | 累计调用 ≤24 | 训练序列 ≤8,192 | 每步提示加目标 ≤8,192 | 单步目标 ≤192 | 接续目标 ≤2,048 | 全部通过 |',
      '|---|---:|---:|---:|---:|---:|---:|']
for k,title in arms.items():
    y=data['arms'][k]['passed']
    body.append('| '+title+' | '+' | '.join(f'{y[tag]}/371' for tag in
        ('calls','training_context','turn_context','turn_target','generation_target','joint'))+' |')
body+=['','每个候选状态都要能重放正确参考动作和提交。通过数描述这些参考路径能否容纳在原限制内。不能据此判断模型是否会生成这些路径。','',
       '## 成对变化','',
       '对照减去图复用的差，正值表示图法使用量更小。以下按题保留所有反向变化。','',
       '| 对照 | 指标 | 总差 | 相对降幅 | 图法较少 | 持平 | 图法较多 |','|---|---|---:|---:|---:|---:|---:|']
for key in ('prefix','ordered'):
    for metric in ('calls','train_input','supervised','action_targets','reference_prefill_sum','maximum_turn'):
        d=data['paired_deltas'][key+'_minus_dag'][metric]
        body.append(f'| {arms[key]} | {metrics[metric]} | {d["total_delta"]:,} | {d["pct_delta"]:.2f}% | {d["reduced"]} | {d["tied"]} | {d["increased"]} |')
body+=['','## 各题长度分布','',
       '除调用次数外均以 token 计。P95 取升序第 353 个观测值。','',
       '| 指标 | 方法 | 总量 | 均值 | 中位数 | P95 | 最大 |','|---|---|---:|---:|---:|---:|---:|']
for metric,mname in metrics.items():
    for k,title in arms.items():
        v=fmt(k,metric)
        body.append(f'| {mname} | {title} | {v["total"]:,} | {v["mean"]:.2f} | {v["median"]:,} | {v["p95"]:,} | {v["max"]:,} |')
body += ['', '## 验证和解释边界','',
         '从冻结台账的逐节点复用记录独立重建新调用。检查全部 371 条原始回合和 1,113 条参考接续，核对调用数、依赖表达式、内部结果、追加事件摘要、答案提交和官方比较器。每题三组的初始提示 token 指纹均相同。','',
         '实际调用本地 Qwen2.5-3B-Instruct 分词器和原有的 training_data.tokenize_trajectory。训练序列保留既有历史和工具返回，只有后续助手动作、finish 和最后 Done. 参与监督。沿用原 token_check 口径，接续生成上限按第一个新动作至 finish 的目标跨度计算，执行终止后的 Done. 不计入接续生成。','',
         '沿参考路径累计提示是每次追加动作之前完整提示长度的加总，不含批次填充。所有数值仅对应离线构造与未裁剪分词，不是实际训练量、模型实测生成量、GPU 成本或推理速度。','',
         '[分析范围](PROTOCOL.md) · [汇总](run_v1/summary.json) · [匿名逐题统计](run_v1/rows.jsonl) · [构造复核](audit.py) · [计数复核](recount.py)','']
with (root/'REPORT.md').open('x',encoding='utf-8') as f:
    f.write('\n'.join(body))
print('Recounted',len(rows),'cases and',len(rows)*3,'continuations')
