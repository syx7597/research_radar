"""Single-worker, offline E-history supplement. Read only after independent full-QA verification."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ARCHIVE="results/agent_feedback/ace_20261212_v1/dag/"
PRIMARY=4
OFFSETS=(0,2,4,8)
E=("E_20261003","E_20261004")
AC=("A_20261003","C_20261003","A_20261004","C_20261004")
METHODS=("restart","prefix","ordered","dag")
PROTOCOL_PIN="e392b24bae8f3a683160fb86a94c85f7ac84c9c7314c951ee50b9bd7b42a4f0f"
ANALYZER_PIN="58ed08c010bf3ac959ac9a73dbdbffb56ff699839f0e5515c7cf4832b1f44f20"
RUN_PROTOCOL="2687c24b9767e27bc11f402b157e8789db636a3e5ffa0b605479bb04979ba4b6"
PINS={
    "experiments/recovery_ace/repair_dag.py":"918435f11a3ce323d5c90ab82c0ff03f7d4737e518074f81eb0b7609c644e63c",
    "experiments/recovery_ace/repair_transfer.py":"457987f5a4c86186082c2f281b25d006cc1a35adde8486a2aeda0de332f90780",
    ARCHIVE+"PROTOCOL.md":"739782635cca9df4fcd36af0e327c26e39d2d4b211196273782657d2268f3599",
    ARCHIVE+"TRANSFER_PROTOCOL.md":"22a775033d8b158a93e783916d048f9a17f4a5af4659c410d711343ae7d74930",
    ARCHIVE+"recount.py":"0ac2ae376e32c014c5d49cc23f4b8433d31c5b69b2fca2fea063cc68dd61f34f",
    ARCHIVE+"transfer_v1/summary.json":"40ea41d0ba7cf9554c8a798ea5ecd5eedca2120882377df657cd241b391ea281",
    ARCHIVE+"transfer_v1/states.jsonl":"f22e15d9cad1ba7bad44e8b2fb5d28272a0fd426b431740517eb046dc516532a",
    ARCHIVE+"transfer_recount.json":"557b3e6f5782f4139fb2221795603b695c73844dea6f8fbfcf3c95a042acd57c",
}


def require(condition,message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def module(path,name,expected):
    require(sha(path)==expected,"Unexpected analysis script identity")
    spec=spec_from_file_location(name,path)
    target=module_from_spec(spec)
    spec.loader.exec_module(target)
    return target


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def gate(review,run,analysis):
    """No E files may be read unless the local independent recount has already passed."""
    require(not review.is_symlink() and review.is_file(),"Require the independent verified summary")
    verified=load(review)
    require(verified["status"]=="verified" and verified["questions"]==2000 and
            verified["study"]=="E_on_previously_evaluated_project_holdout" and
            verified["script_sha256"]==ANALYZER_PIN and verified["independent_scoring"] is True and
            verified["producer_reported_replay_rows"]==4000 and
            verified["verified_run_sha256"]["protocol.json"]==RUN_PROTOCOL,
            "Prior independent six-arm recount not verified")
    anchor=verified["contrasts"]["C-A"]
    require(anchor["delta_pp"]==4.725 and anchor["ci95_pp"]==[3.474375,5.975],
            "Historical comparison changed")
    require(all(verified["verified_old_sha256"][p]==h for p,h in analysis.PINS.items()),
            "Unmatched original reviewed inputs")
    snapshot=analysis.Tree(run)
    receipt=analysis.verify_terminal(snapshot)
    require(verified["verified_run_sha256"]==snapshot.pins,"The verified snapshot changed")
    for arm in E:
        require(verified["arms"][arm]["questions"]==2000 and
                verified["arms"][arm]["correct"]==receipt["correct"][arm],
                "The reviewed E counts do not match")
    return verified,snapshot


def check_stats(rows,summary):
    """Separate calculation of the declared strict and detail-only denominators."""
    for t in OFFSETS:
        one=[r for r in rows if r["t"]==t]
        require(len(one)==summary["failed"]==len({r["qid"] for r in one}),"Unpaired or repeated assignment")
        for name in ("strict","detail_sensitivity"):
            tally=summary["offsets"][str(t)][name]
            statuses=Counter("detail_mismatch" if name=="strict" and r["replay"]=="detail" else r["status"]
                             for r in one)
            ok=[r for r in one if r["status"]=="eligible" and
                (name=="detail_sensitivity" or r["replay"]=="exact")]
            require(tally["assigned"]==len(one) and tally["status"]==statuses and
                    len(ok)==tally["eligible"],"Invalid population")
            if not ok:
                continue
            for arm in METHODS:
                costs=[r["results"][arm]["calls"] for r in ok]
                stats=tally["arms"][arm]
                require(stats["total"]==sum(costs) and stats["fits"]==sum(
                    cost<=r["remaining"] for cost,r in zip(costs,ok,strict=True)), "Bad totals")
                if arm!="dag":
                    dist=Counter(cost-r["results"]["dag"]["calls"] for r,cost in zip(ok,costs,strict=True))
                    require(dist==tally[arm+"_vs_dag"]["histogram"] and min(dist)>=0,"Savings differ")


def summarize(transfer,items):
    if items:
        result=transfer.summarize(items)
    else:
        blank=transfer.d.stats([])
        result={"source":2000,"failed":0,"replay":{},"offsets":{str(t):{
            "strict":blank,"detail_sensitivity":blank,"strict_strata":{k:blank for k in
            ("shared","no_shared","seen","unseen","multi_input","unary_or_nullary")},
            "first_cases_in_id_order":{}} for t in OFFSETS}}
    check_stats(items,result)
    return result


def historic(root,transfer):
    summary=load(root/(ARCHIVE+"transfer_v1/summary.json"))
    previous=load(root/(ARCHIVE+"transfer_recount.json"))
    require(previous["status"]=="verified" and previous["states_sha256"]==summary["states_sha256"]==
            PINS[ARCHIVE+"transfer_v1/states.jsonl"],"Prior transfer records not certified")
    groups={arm:[] for arm in AC}
    with (root/(ARCHIVE+"transfer_v1/states.jsonl")).open() as src:
        for row in map(json.loads,src):
            groups[row["group"]].append(row)
    for arm in AC:
        check_stats(groups[arm],transfer.summarize(groups[arm]))
        original=summary["groups"][arm]
        require(json.loads(json.dumps(transfer.summarize(groups[arm])))==original,
                "Prior four-arm statistics did not reproduce")
    return groups


def intersection(groups,transfer):
    result=transfer.compare(groups)
    result["all_failed"]=result.pop("all_four_failed")
    result["model_count"]=len(groups)
    failed=set.intersection(*({r["qid"] for r in rows if r["t"]==0} for rows in groups.values()))
    require(len(failed)==result["all_failed"],"Failure intersection mismatch")
    for t in OFFSETS:
        joint=failed.intersection(*({r["qid"] for r in x if r["t"]==t and r["status"]=="eligible"
                                    and r["replay"]=="exact"} for x in groups.values()))
        totals=result["offsets"][str(t)]
        require(totals["eligible_all"]==len(joint),"Wrong common subset")
        for arm,records in groups.items():
            rows=[r for r in records if r["t"]==t and r["qid"] in joint]
            require(len(rows)==len(joint),"Overlapping rows within a question")
            for method in METHODS:
                if rows:
                    require(sum(r["results"][method]["calls"] for r in rows)==
                            totals["arms"][arm]["arms"][method]["total"],"Wrong common calls")
    return result


def compute(root,verified,snapshot,transfer,checker):
    d=transfer.d
    gold=d.indexed(root/transfer.GOLD)
    train=d.indexed(root/(d.D+"train.gold.jsonl"))
    require(len(train)==5000 and len(gold)==2000 and not set(train)&set(gold),"Split identity")
    shapes={d.skeleton(v) for v in train.values()}
    del train
    old=historic(root,transfer)
    ex=d.KoPLExecutor(root/d.KB,source_root=root/d.BASE)
    groups={}
    audit={}
    for arm in E:
        print("Starting verified CPU replay",arm,flush=True)
        inputs={}
        for part in (0,1):
            path=f"predictions/{arm}_part{part}.jsonl"
            for rec,q in zip(snapshot.lines(path),list(gold)[part*1000:(part+1)*1000],strict=True):
                require(rec["id"]==q and q not in inputs,"Wrong order")
                inputs[q]=rec
        failed=[q for q in sorted(gold) if not d.compare_answers(gold[q]["answer"],inputs[q]["prediction"])]
        require(len(failed)==2000-verified["arms"][arm]["correct"],"I/O alignment or scoring changed")
        items=[]
        count=Counter()
        for i,q in enumerate(failed,1):
            rows=list(d.evaluate(ex,arm,inputs[q],gold[q],shapes))
            require([r["t"] for r in rows]==list(OFFSETS),"Wrong fixed positions")
            for row in rows:
                require(row["qid"]==checker.qid(q),"Wrong state provenance")
                if row["status"]=="eligible":
                    checker.recompute(row,inputs[q],gold[q])
                    count["strict" if row["replay"]=="exact" else "detail_only"]+=1
            items.extend(rows)
            if i%50==0:
                print(arm,"verified histories",i,flush=True)
        groups[arm]=items
        audit[arm]={"strict":count["strict"],"including_detail":sum(count.values())}
        del inputs
        print("CPU replay complete",arm,flush=True)
    del ex
    combined={**old,**groups}
    reports={arm:summarize(transfer,items) for arm,items in combined.items()}
    return groups,reports,audit,intersection(groups,transfer),intersection(combined,transfer)


def costs(row):
    return [row["arms"][k]["total"] for k in METHODS] if row["eligible"] else ["—"]*4


def reduction(row):
    if not row["eligible"]:
        return "—"
    return "{:.2f}%".format(100*row["ordered_vs_dag"]["saved"]/row["arms"]["ordered"]["total"])


def render(report):
    out=["# 依赖图复用的 E 组补充分析","",
         "沿用已评过的 2,000 题及 A/C 的四种离线构造。E1、E2 是用重复动作作为训练干扰的两个续训检查点。只把真实失败轨迹中仍有后续动作的位置交给构造器。新候选池和主实验不属于本表。","",
         "## 主交接位置的六组结果","",
         "k 为共同成功前缀长度。首个分歧之后再保留 4 次实际调用，所有方法从 h = k + 5 开始。四种方法列为追加调用总次数，含最终提交。","",
         "| 模型 | 失败 | 严格可交接 | 从头重跑 | 共同前缀 | 按序 | 图法 | 相对按序节约 | 图法预算内通过 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def table(row):
        out.append("| "+" | ".join(map(str,row))+" |")
    def label(arm):
        return arm[0]+("1" if arm.endswith("03") else "2")
    for a,g in report["groups"].items():
        row=g["offsets"]["4"]["strict"]
        table([label(a),g["failed"],row["eligible"],*costs(row),reduction(row),
               row["arms"]["dag"]["fits"] if row["eligible"] else "—"])
    out.extend(["","## E 组四个位置与预算","",
         "每格依次为总调用次数和预算内可用题数。实际调用上限为 24。","",
         "| 组别 | t | 严格可交接 | 从头重跑 | 共同前缀 | 按序 | 图法 | 比前缀变短题数 | 比按序变短题数 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for a in E:
        for t,block in report["groups"][a]["offsets"].items():
            r=block["strict"]
            pairs=[str(cell["total"])+" / "+str(cell["fits"]) for cell in r.get("arms",{}).values()]
            table([label(a),t,r["eligible"],*(pairs or ["—"]*4),
                   r.get("prefix_vs_dag",{}).get("lower","—"),r.get("ordered_vs_dag",{}).get("lower","—")])
    out.extend(["","## 主位置的多输入与零或单输入程序","",
        "| 组别 | 多输入题数 | 按序→图法 | 变短题数 | 零或单输入题数 | 按序→图法 | 变短题数 |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for a,g in report["groups"].items():
        r=g["offsets"]["4"]["strict_strata"]
        one=[label(a)]
        for shape in ("multi_input","unary_or_nullary"):
            cell=r[shape]
            one.extend([cell["eligible"],"→".join(map(str,costs(cell)[-2:])),
                        cell.get("ordered_vs_dag",{}).get("lower","—")])
        table(one)
    common=report["common_six"]
    out.extend(["","## 共同失败交集","",f'六组均失败的题目为 {common["all_failed"]} 道。以下各行只比较在该位置对六组都严格可用的同题集合，数值为按序→图法所需追加调用。交集为空时不计算。',"",
                "| t | 交集题数 | A1 | C1 | A2 | C2 | E1 | E2 |","|---|---:|---:|---:|---:|---:|---:|---:|"])
    for t,block in common["offsets"].items():
        table([t,block["eligible_all"],*("→".join(map(str,costs(block["arms"][a])[-2:])) for a in AC+E)])
    out.extend(["","## 严格重放与敏感性",""])
    for a in E:
        g=report["groups"][a]
        r=g["offsets"]["4"]
        statuses={"reference_step_failed":"参考执行失败","reference_wrong_answer":"参考答案不符",
                  "reference_finish_failed":"参考终止失败","missing_position":"历史长度不足",
                  "terminal":"已停止","replay_mismatch":"其他重放不一致","detail_mismatch":"拒绝调用的异常详情变化"}
        excluded="、".join(f"{statuses.get(k,k)} {v}" for k,v in r["strict"]["status"].items() if k!="eligible")
        alt=r["detail_sensitivity"]
        out.append(f'- {label(a)} 主位置排除 {excluded or "0"}。仅放宽错误详情文字后有 {alt["eligible"]} 题，按序与图法分别为 {costs(alt)[2]}、{costs(alt)[3]} 次追加调用。')
    out.extend(["","严格分析与放宽错误文本的结果分开。当前检查不涉及新训练或新推理。可交接集合会随 t 和模型变化，各行不能累加为独立样本。缩短的是具有参考程序的监督目标，模型回答能力及实际推理速度仍需分别评价。"])
    return "\n".join(out)+"\n"


def write(report,rows,out):
    out.mkdir(mode=0o700,parents=True)
    with (out/"states_E.jsonl").open("x",encoding="utf-8") as f:
        for a in E:
            for r in rows[a]:
                f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
    report["e_states_sha256"]=sha(out/"states_E.jsonl")
    with (out/"counts.csv").open("x",encoding="utf-8-sig",newline="") as f:
        table=csv.writer(f)
        table.writerow(["model","t","stratum","method","failed_all","eligible","calls_total","calls_avg",
                        "fits","fits_pct_eligible","fits_pct_all_failures","saved_vs_method","shorter_count"])
        for arm,g in report["groups"].items():
            for t,block in g["offsets"].items():
                for s,cell in {"strict":block["strict"],"detail_sensitivity":block["detail_sensitivity"],
                               **block["strict_strata"]}.items():
                    for method in METHODS:
                        a=cell.get("arms",{}).get(method,{})
                        change=cell.get(method+"_vs_dag",{})
                        table.writerow([arm,t,s,method,g["failed"],cell["eligible"],
                                a.get("total"),a.get("mean"),a.get("fits"),a.get("fits_pct_eligible"),
                                (a["fits_pct_all"] if a and s in ("strict","detail_sensitivity") else ""),
                                change.get("saved"),change.get("lower")])
    (out/"REPORT.md").write_text(render(report),encoding="utf-8")
    (out/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def main():
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("root","run","review","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--analyzer",type=Path,default=HERE.parent/"ace_full_analysis/analyze.py")
    args=cli.parse_args()
    root=args.root.resolve(strict=True)
    out=args.out.resolve()
    require(__debug__ and not sys.flags.ignore_environment and os.getenv("PYTHONHASHSEED")=="20261003",
            "Use PYTHONHASHSEED=20261003 python3 -B -S, without -I, -E or -O")
    sys.dont_write_bytecode=True
    require(not out.exists() and not args.out.is_symlink() and not out.is_relative_to(root)
            and not out.is_relative_to(args.run.resolve()),"New destination outside the project and mirror required")
    require(sha(HERE/"PROTOCOL.md")==PROTOCOL_PIN,"Protocol revision")
    analysis=module(args.analyzer,"_full_review",ANALYZER_PIN)
    pin=sha(args.review)
    verified,snapshot=gate(args.review,args.run,analysis)
    for name,expected in PINS.items():
        require(sha(root/name)==expected,"Prior DAG evidence changed")
    sys.path.insert(0,str(root))
    from experiments.recovery_ace import repair_transfer as transfer
    d=transfer.d
    require(Path(transfer.__file__).resolve()==(root/"experiments/recovery_ace/repair_transfer.py").resolve()
            and Path(d.__file__).resolve()==(root/"experiments/recovery_ace/repair_dag.py").resolve(),
            "Wrong algorithm source")
    checker=module(root/ARCHIVE/"recount.py","_dag_independent",PINS[ARCHIVE+"recount.py"])
    # The prior hashes cover only the old, previously scored 2,000-question set.
    inputs=transfer.verify(root,root/ARCHIVE/"TRANSFER_PROTOCOL.md")
    require(transfer.ARMS==AC and d.OFFSETS==OFFSETS and d.STRATEGIES==METHODS,"Frozen comparison changed")
    rows,reports,audit,two,six=compute(root,verified,snapshot,transfer,checker)
    snapshot.recheck()
    require(pin==sha(args.review),"Changed prior full-QA review")
    for name,h in {**PINS,**inputs}.items():
        require(sha(root/name)==h,"Changed archived input")
    report={"status":"verified","scope":"posthoc_offline_target_construction_only",
            "python":sys.version.split()[0],"workers":1,"max_calls":24,"primary_offset":PRIMARY,"offsets":OFFSETS,
            "script_sha256":sha(__file__),"protocol_sha256":PROTOCOL_PIN,"review_sha256":pin,
            "reviewer_sha256":ANALYZER_PIN,"old_inputs_sha256":{**PINS,**inputs,**d.CODE},
            "verified_run_sha256":snapshot.pins,"groups":reports,"audit_E":audit,
            "common_E":two,"common_six":six,"no_model_inference":True}
    write(report,rows,out)
    print("All E states independently recounted. See REPORT.md.",flush=True)


if __name__=="__main__":
    main()
