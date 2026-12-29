"""Post-hoc structure coverage on the archived 2026-10 project holdout only.

Uses only Python's standard library, an explicit read-only root and fixed input
paths and hashes. The report has no questions, labels, examples, or model rows.
Place the original protocol.md in the new output folder before running.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

PROTOCOL_SHA = "29da835f9d97b6f2144f92ff4e5c426514563950700614fede3d7eb3bd3c2395"
SEED, REPS = 20261003, 5000
DATA = "data/agent_feedback/"
RESULT = "results/agent_feedback/"
REBUILT = RESULT + "rebuild_20261130_v2/public_recheck_20261201_v1/analysis/question_results.private.jsonl"
ARMS = ("A_20261003", "C_20261003", "A_20261004", "C_20261004")
OLD = tuple(RESULT + name + ".scored.jsonl" for name in
            ("clean_holdout_v1", "recovery_holdout_v1", "clean_holdout_seed20261004", "recovery_holdout_seed20261004"))
PINS = {
    DATA+"train.gold.jsonl": "2c1d811e95c17a58000bff0aa601b5fa7e2d6337aab58685aebd86ff50f8896c",
    DATA+"train.success.jsonl": "e657aac461410424115355ad4868cc8d8d4988ae59f59757b008d4cf9e941598",
    DATA+"recovery.recovery.jsonl": "291924523abce59dd5579a265c7574cdf8499af7487066594fe55f66e979df88",
    DATA+"holdout.gold.jsonl": "05ae200a046a9007ee7b89e151a245c050977b40df8af9d4d176c3145e71b2db",
    OLD[0]: "561d7e0a2b438e243230aa0789a455ecb3be9743108844152b64925f56ecba2d",
    OLD[1]: "79623db643116d0c806760f496d8d0f7a8ed432c479421152cbba0aaa76f86aa",
    OLD[2]: "80aeb94f96213067d6cbe66dfb9e4b288a518d689ce15f2bb1e25be7d55f408f",
    OLD[3]: "f0d55a944bfc78b6655c735dff1639dbbc2ab68871748d7328053628f20185de",
    REBUILT: "77d5cec4d540c998ad1d866625afc5a43b40dda7978e7176b9555f34d09833a2",
}
EXPECTED = {"historical": [1565,1658,1585,1682], "rebuilt": [1556,1664,1595,1676]}
GROUPS = {
    "initial_shape": ("seen", "unseen"),
    "paired_shape": ("seen", "unseen"),
    "find": ("none", "all_seen", "mixed", "all_unseen"),
}
NAMES = {"initial_shape":"4,999 题骨架", "paired_shape":"418 题骨架", "find":"Find 字面值",
         "seen":"已见", "unseen":"未见", "none":"无 Find", "mixed":"部分已见",
         "all_seen":"全部已见", "all_unseen":"全部未见", "historical":"历史模型", "rebuilt":"重建模型"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(rows, size):
    result = {}
    for row in rows:
        key = row["id"]
        require(isinstance(key, str) and key not in result, "Missing or duplicate question ID")
        result[key] = row
    require(len(result) == size, "Incomplete frozen inventory")
    return result


def frozen(root, name, size):
    require(name in PINS, "Unregistered file")
    path = root / name
    require(path.resolve().is_relative_to(root) and not path.is_symlink(), "Unexpected input alias")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == PINS[name], "SHA-256 mismatch: "+name)
    return index((json.loads(line) for line in data.splitlines()), size)


def shape(program):
    """Preserve branch indices/order and functions, excluding all literal inputs."""
    require(program, "Empty program")
    out = []
    for i, action in enumerate(program):
        deps = action["dependencies"]
        require(isinstance(deps, list) and all(type(k) is int and 0 <= k < i for k in deps),
                "Invalid dependency index")
        out.append((action["function"], tuple(deps)))
    return tuple(out)


def names(program):
    return {a["inputs"][0] for a in program if a["function"] == "Find"}


def find_class(literals, vocabulary):
    if not literals:
        return "none"
    if literals <= vocabulary:
        return "all_seen"
    return "all_unseen" if literals.isdisjoint(vocabulary) else "mixed"


def coverage(train, success, pairs, held):
    require(set(pairs) <= set(success) <= set(train), "Training ID eligibility mismatch")
    require(set(held).isdisjoint(train), "Holdout/training ID overlap")
    shapes = {qid:shape(train[qid]["program"]) for qid in success}
    all_shapes, paired_shapes = set(shapes.values()), {shapes[qid] for qid in pairs}
    vocab = {name for qid in success for name in names(train[qid]["program"])}
    inventory = {axis:{group:[] for group in levels} for axis,levels in GROUPS.items()}
    hold_shapes = {}
    for qid, row in held.items():
        sig = hold_shapes[qid] = shape(row["program"])
        inventory["initial_shape"]["seen" if sig in all_shapes else "unseen"].append(qid)
        inventory["paired_shape"]["seen" if sig in paired_shapes else "unseen"].append(qid)
        inventory["find"][find_class(names(row["program"]), vocab)].append(qid)
    return inventory, hold_shapes, {"initial_shapes":len(all_shapes), "paired_shapes":len(paired_shapes),
             "training_find_literals":len(vocab), "held_shapes":len(set(hold_shapes.values()))}


def outcomes(root, held):
    old = [frozen(root, path, len(held)) for path in OLD]
    new = frozen(root, REBUILT, len(held))
    require(all(set(table)==set(held) for table in [*old, new]), "Holdout prediction IDs differ")
    require(all(set(row["correct"]) == set(ARMS) for row in new.values()), "Wrong rebuilt arm set")
    stages = {"historical":{i:tuple(t[i]["correct"] for t in old) for i in held},
              "rebuilt":{i:tuple(new[i]["correct"][a] for a in ARMS) for i in held}}
    for key, rows in stages.items():
        require(all(type(k) in (bool,int) and k in (0,1) for row in rows.values() for k in row),
                "Non-binary correctness")
        require(list(map(sum, zip(*rows.values()))) == EXPECTED[key], "Wrong arm-level totals")
    return stages


def interval(draws):
    values = sorted(draws)
    def quantile(q):
        pos = q*(len(values)-1)
        k = math.floor(pos)
        return values[k]+(pos-k)*(values[math.ceil(pos)]-values[k])
    return [quantile(.025), quantile(.975)]


def summarize(ids, shapes, outcomes, rng, reps):
    n = len(ids)
    if not n:
        return {"questions":0, "distinct_shapes":0, "estimable":False}, []
    points = [outcomes[i] for i in ids]
    totals = list(map(sum, zip(*points)))
    a,c,b,d = totals
    net = [c-a,d-b]
    # Each entry is twice the per-question, two-seed average advantage.
    freq = Counter((y-x)+(v-u) for x,y,u,v in points)
    vals = (-2,-1,0,1,2)
    weights = [freq[k] for k in vals]
    samples = [50*sum(rng.choices(vals, weights=weights, k=n))/n for _ in range(reps)]
    result = {"questions":n, "distinct_shapes":len({shapes[i] for i in ids}),
              "estimable":True, "small_n":n<50, "constant_delta":len(freq)==1,
              "correct_counts":dict(zip(ARMS,totals)), "net_by_seed":net,
              "a_pct":50*(a+b)/n, "c_pct":50*(c+d)/n,
              "delta_pp":50*sum(net)/n, "ci95_pp":interval(samples)}
    return result, samples


def analyze_stage(inventory, shapes, outcomes, reps=REPS):
    require(set(shapes)==set(outcomes) and outcomes, "Question inventory mismatch")
    total,_ = summarize(list(shapes), shapes, outcomes, random.Random(SEED), reps)
    result = {"overall":total,"strata":{},"increment_contrasts":{}}
    for axis, groups in inventory.items():
        flat = [i for ids in groups.values() for i in ids]
        require(set(flat)==set(shapes) and len(flat)==len(shapes), "Overlapping or incomplete strata")
        rng = random.Random(SEED)
        summaries, draws = {}, {}
        for key, ids in groups.items():
            summaries[key], draws[key] = summarize(ids, shapes, outcomes, rng, reps)
        for arm, count in total["correct_counts"].items():
            require(sum(g.get("correct_counts",{}).get(arm,0) for g in summaries.values()) == count,
                    "Stratum correctness totals do not sum to overall totals")
        result["strata"][axis] = summaries
        x,y = ("all_unseen","all_seen") if axis=="find" else ("unseen","seen")
        gap = {"contrast":x+"_minus_"+y,"estimable":False}
        if draws[x] and draws[y]:
            gap.update(estimable=True, delta_pp=summaries[x]["delta_pp"]-summaries[y]["delta_pp"],
                       ci95_pp=interval([u-v for u,v in zip(draws[x], draws[y],strict=True)]),
                       small_n=summaries[x]["small_n"] or summaries[y]["small_n"],
                       constant_delta=summaries[x]["constant_delta"] and summaries[y]["constant_delta"])
        result["increment_contrasts"][axis] = gap
    return result


def analyze(root):
    train = frozen(root, DATA+"train.gold.jsonl",5000)
    success = frozen(root, DATA+"train.success.jsonl",4999)
    pairs = frozen(root, DATA+"recovery.recovery.jsonl",418)
    held = frozen(root, DATA+"holdout.gold.jsonl",2000)
    require(all(r["correct"] is True and r["source"]=="gold_success" for r in success.values()),
            "Invalid training demonstration")
    require(all(r["pair_id"]==i and r["source"]=="real_failure_recovery" for i,r in pairs.items()),
            "Invalid training pair")
    inventory, shapes, stats = coverage(train,success,pairs,held)
    stages = outcomes(root, held)
    reports = {stage:analyze_stage(inventory,shapes,rows) for stage,rows in stages.items()}
    require([r["overall"]["delta_pp"] for r in reports.values()] == [4.75,4.725], "Wrong overall gain")
    return {"analysis":"posthoc_archived_holdout_structure_v1", "protocol_sha256":PROTOCOL_SHA,
            "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "inputs_sha256":PINS, "historical_and_rebuilt_same_holdout":True, "model_inference_runs":0,
            "bootstrap":{"unit":"question with both seeds", "replicates":REPS, "seed":SEED,
                         "interval":"pointwise percentile 95%, unadjusted for exploratory comparisons"},
            "counts":stats, "results":reports}


def fmt(row):
    if not row["estimable"]:
        return "无样本"
    suffix = ("¹" if row["small_n"] else "") + ("²" if row["constant_delta"] else "")
    lo,hi = row["ci95_pp"]
    return f'{row["delta_pp"]:+.3f} [{lo:.3f}, {hi:.3f}]{suffix}'


def report(data):
    lines=["# 原项目留出集的结构覆盖与恢复监督收益", "",
           "本次对原有 2,000 题做事后分层，历史与重建模型使用相同题目。每题先取两个续训种子的正确率差均值，再按题做 5,000 次配对重采样。增量和区间以百分点计。", ""]
    counts = data["counts"]
    lines += [f'初始监督的 4,999 题覆盖 {counts["initial_shapes"]} 种骨架，配对的 418 题覆盖 {counts["paired_shapes"]} 种。留出题共 {counts["held_shapes"]} 种骨架。训练中 Find 的不同名称共 {counts["training_find_literals"]:,} 个。', ""]
    first, second = [x["strata"] for x in data["results"].values()]
    p, q = first["paired_shape"]["unseen"], second["paired_shape"]["unseen"]
    lines += [
        f'**在 {p["questions"]} 道骨架未出现于 418 对恢复样本的题上，C 相对 A 的平均正确率增量在历史模型为 {p["delta_pp"]:.2f} 个百分点，在重建模型为 {q["delta_pp"]:.2f} 个百分点。** 每轮的两个续训种子均有正向增量。骨架在全部初始成功示范中也没有出现的题只有 {first["initial_shape"]["unseen"]["questions"]} 道，对全新结构的外推仍需谨慎。',
        "",
        "Find 名称全未见组在重建模型上的点估计仍为正，区间包含零。两轮共六项未见组与已见组的增量差区间均含零，配对骨架的组间差在两轮方向相反。现有分层结果不足以认定某一组的收益更大。",
        ""]
    for stage, r in data["results"].items():
        lines += ["## "+NAMES[stage], "", "| 分组 | 题数 | 骨架数 | A | C | C−A [95% 区间] | 两种子净增题数 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        def add(name, row):
            if not row["estimable"]:
                lines.append(f"| {name} | 0 | 0 | — | — | 无样本 | — |")
                return
            n,m = row["net_by_seed"]
            lines.append(f'| {name} | {row["questions"]} | {row["distinct_shapes"]} | {row["a_pct"]:.3f}% | {row["c_pct"]:.3f}% | {fmt(row)} | {n:+d} / {m:+d} |')
        add("全部",r["overall"])
        for axis,groups in r["strata"].items():
            for group,row in groups.items():
                add(NAMES[axis]+"·"+NAMES[group],row)
        lines.append("")
    lines += ["## 未见组和已见组的增量差", "",
              "比较两个组的 C−A 增量，各组分别按题独立重采样。正值表示未见组增量更大。Find 对比仅比较全未见和全见两组。", "",
              "| 分组 | 历史模型 | 重建模型 |", "|---|---:|---:|"]
    for axis in GROUPS:
        x,y = [fmt(s["increment_contrasts"][axis]) for s in data["results"].values()]
        lines.append(f"| {NAMES[axis]} | {x} | {y} |")
    lines += ["", "¹ 少于 50 题，估计精度有限。A 指普通续训，C 指恢复续训。两轮各有两个相同编号的续训种子，依次为 20261003、20261004。增量计算使用未舍入数值。", "",
              "骨架只保留有序函数及依赖编号，忽略字面参数。Find 只看首个输入字符串是否出现于 4,999 题的参考程序。未见名称仍可能是已知实体。配对未见骨架可能在初始训练中出现。三套分组各自覆盖 2,000 题，组与组跨表有重合，骨架数也不能跨行相加。", "",
              "区间针对给定模型和划分，未作探索性多重比较校正。不同组可能在长度、难度与操作组成上不同。该分析不能单独确认因果机制、实体隔离或跨数据集泛化。详见 [方案](protocol.md) 与 [逐项统计](summary.json)。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root, out = args.root.resolve(strict=True), args.out.resolve(strict=True)
    require(not out.is_relative_to(root), "Outputs must be separate from the read-only source")
    require(hashlib.sha256((out/"protocol.md").read_bytes()).hexdigest()==PROTOCOL_SHA, "Missing or changed protocol")
    require(not any((out/name).exists() for name in ("summary.json","report.md")), "Preserve previous outputs")
    summary = analyze(root)
    for name, body in (("summary.json", json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+"\n"),
                       ("report.md", report(summary))):
        with (out/name).open("x", encoding="utf-8") as f:
            f.write(body)
    print("Both archived totals and all three partitions verified.")


if __name__=="__main__":
    main()
