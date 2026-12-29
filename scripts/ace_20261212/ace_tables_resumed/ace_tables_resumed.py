"""ACE_20261212_v1 resume_01 only, aggregate-only release after the two-controller audit.

Python >= 3.10, no project imports. No question, reference, log, prediction, model,
or state file is opened. Mirror paths below are fixed aggregate manifests only.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile

VERSION = "ACE_20261212_v1"
RUN = VERSION.lower()
DATA, RESULT = "data/" + RUN, "results/agent_feedback/" + RUN
FINAL = RESULT + "/final.json"
BUNDLE = RESULT + "/bundle.json"
PROTOCOL = RESULT + "/protocol.json"
POOL = RESULT + "/pool_manifest.json"
TRAIN = DATA + "/training/manifest.json"
E_DATA = DATA + "/training/E.jsonl"
PROBE = DATA + "/probe.questions.jsonl"
QUESTIONS, GOLD = DATA+"/pool/pool.questions.jsonl", DATA+"/pool/pool.gold.jsonl"
REVIEWER = "77efedfafd87f3f812bfed95e856ba1720c70b8a24de0b18f90bbf75829592f9"
FIRST_PID,SECOND_PID=1029542,1034206
PRECHECKED=34
PREVIOUS_ROWS=1120
ORIGINAL_LAUNCH=DATA+"/launch.json"
RESUME_DIR=DATA+"/resume_01"
RESUME_LAUNCH=RESUME_DIR+"/launch.json"
RESUME_PRIOR=RESUME_DIR+"/prior.json"
RESUME_DONE=RESUME_DIR+"/complete.json"
RESUME_SCRIPT=RESUME_DIR+"/resume.py"
ORIGINAL_LOG=DATA+"/controller.log"
ORIGINAL_TAGS=("probe", "collector_0", "collector_1", "E_20261003", "E_20261004",
               "A_20261003_part0", "A_20261004_part0", "C_20261003_part0", "C_20261004_part0")
REMAINING_TAGS=("E_20261003_part0", "E_20261004_part0", "A_20261003_part1", "A_20261004_part1",
                "C_20261003_part1", "C_20261004_part1", "E_20261003_part1", "E_20261004_part1")
RESUME_PINS={
    ORIGINAL_LAUNCH:"0627d1186c94a434b769c8f570aed2a86f2e371b69fbfb00ffc659119ebdc08a",
    RESUME_SCRIPT:"db78f6073a4f5bf5c303b14189ba05387272a3746340c8da120e69dbe97a92d2",
    RESUME_PRIOR:"d2d4ec869f3fab00c3c305ffb9e59e68ffcee353e29ae4b78c409366afcdd172",
    RESUME_LAUNCH:"ab7b38c53e4fc68a294bb852e480232d45a710ae4a6dc42caf446ad50fe6ede8",
}
FIXED_TIMES=(1797092639.1061018,1797099712.157489,1797099714.3777654)
TICKS=("107571068","108278595")
FIXED_PAIRS=280
FIXED_OLD_HOURS=6.179068802528911
PINS = {
    BUNDLE:"313db38d22579fac3b83b459b6fe815bc5d0ca8395011a723a8cdf50908f5168",
    PROTOCOL:"abaa36789a63614b667cf073270a0a363a0a54c605d7f434a31504861be452bd",
    POOL:"dc3ff9b19b3d43eee8f2a5504debfbd578eaf4b5fcd970c700fce275f81596b1",
    TRAIN:"7f21a447cc697933c71f7e9877915bf9d5207011d57dbed7663e34fcf5698a19",
    QUESTIONS:"7ee1fb06301b9d49004435e6c82a5b6e2e35c44e648f92b9335c2df10ed962ac",
    GOLD:"526c2cea322667ee080b999b1feda0e9a2faf4519e68ecd2ff69577751f8b793",
    E_DATA:"b26964bbba361c41813f267fa544968e42a507b821c90870c543bdfb4eeae2e2",
    PROBE:"0a88c8fa2b3deb9aaf0631a79af1c79c1030794700b0150e0ede739e00e8bbb3",
}
STATIC = {
    "I":"6803d9629a6e2fcd8f8421ff63bfef3c8b9ac1eba27ebda50bf33a16e3fcc591",
    "A_20261003":"74eb66331929a9d05f2de13f8f0ac5cbfd7ab446446bd4f6daac04193a96468d",
    "A_20261004":"f75073ada22c9d450af5a048c1ea81980f8409c66c4ac2e86f59ec20a81ae4e4",
    "C_20261003":"c1d349c81f4faaab7f37e2962bf7b0be20e7042c8eaf9c2d2ff5d56f19584531",
    "C_20261004":"5e58656e91e7529481f428ff101f114f957b42b2f70e8ab72f2ae4a59c04961a",
}
HISTORY_HOURS = 50.47874731149435
SEEDS = (20261003,20261004)
ARMS = tuple(f"{g}_{s}" for g in "ACE" for s in SEEDS)
N,D,INTER = "clean","divergent","D_minus_N"
PAIRS = ("C-E","C-A","E-A")
METRICS = {"correct","finished","rows","continuation_calls","invalid_calls","input_tokens","generated_tokens","total_tokens"}
REASONS = {
    "free_run_answer_correct":"初始模型答对",
    "invalid_reference_program":"参考程序格式不合格",
    "reference_execution_failed":"参考程序执行失败",
    "reference_answer_mismatch":"参考执行与参考答案不符",
    "no_shared_successful_prefix":"没有共同成功前缀",
    "no_reference_divergence_before_stop":"终止前没有参考分歧",
    "reference_already_completed":"参考程序已经完成",
    "shared_prefix_replay_mismatch":"共同前缀重放不符",
    "divergence_replay_mismatch":"分歧重放不符",
    "divergence_terminated_episode":"分歧已终止回合",
    "insufficient_call_budget":"剩余调用额度不足",
    "correct_suffix_execution_failed":"参考后缀执行失败",
    "correct_suffix_observation_mismatch":"参考后缀观察不符",
    "correct_suffix_answer_mismatch":"参考后缀答案不符",
    "reference_token_budget":"参考接续超过分词预算",
    "accepted":"通过构造和预算检查",
}
DIRECTIONS = {
    "C_over_E_on_D":"按冻结规则，本次偏离历史下的结果支持真实分歧组 C 优于重复动作组 E。",
    "E_over_C_on_D":"按冻结规则，本次偏离历史下的结果支持重复动作组 E 优于真实分歧组 C。",
    "inconclusive_not_equivalence":"按冻结规则，现有证据不足以支持 C 或 E 在偏离历史上更优，也不能据此判定两组等效。",
}
class Invalid(ValueError):
    pass

def check(ok, reason):
    if not ok:
        raise Invalid(reason)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def ishash(x):
    return isinstance(x,str) and re.fullmatch(r'[0-9a-f]{64}',x) is not None

def integer(x):
    return type(x) is int and x>=0

def real(x):
    return type(x) in (float,int) and math.isfinite(x)

def equal(x,y):
    if type(y) is float:
        return real(x) and math.isclose(x,y,abs_tol=1e-8,rel_tol=1e-12)
    if type(x) is not type(y):
        return False
    if type(y) is dict:
        return x.keys()==y.keys() and all(equal(x[k],v) for k,v in y.items())
    if type(y) is list:
        return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    return x==y

def match(obj, **wanted):
    check(type(obj) is dict and all(k in obj and equal(obj[k],v) for k,v in wanted.items()),"聚合字段不符")

def decode(raw):
    def pairs(kv):
        d=dict(kv)
        check(len(kv)==len(d),"JSON 重复键")
        return d
    def number(x):
        v=float(x)
        check(math.isfinite(v),"非有限数")
        return v
    d=json.loads(raw,object_pairs_hook=pairs,parse_float=number,parse_constant=number)
    check(type(d) is dict,"要求 JSON 对象")
    return d

def state(p):
    s=p.stat()
    check(p.is_file() and not p.is_symlink() and s.st_nlink==1 and 0<s.st_size<16*1024*1024,"清单文件无效")
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns

class Inputs:
    def __init__(self, mirror, review):
        self.root=Path(mirror).resolve(strict=True)
        self.stats={}
        check(self.root.is_dir() and not Path(mirror).is_symlink(),"镜像根目录无效")
        review=Path(review)
        check(review.suffix.lower()==".json" and not review.resolve().is_relative_to(self.root),"需使用镜像之外的复算 JSON")
        self.review,self.review_hash=self.read(review)
        match(self.review,schema="ace_independent_recount_resume_01_v1",status="verified",version=VERSION,
              question_pool=2000,primary="C-E.divergent",bootstrap_seed=20261212,bootstrap_draws=5000,
              reviewer_script_sha256=REVIEWER,controller_replay_attestation=True,
              independent_executor_replay=False,retokenized=False,model_calls=0,uses_historical_budget_anchor=True,
              independent_score_rule="KQA Pro whether_equal reimplementation, null submission always wrong")
        check(ishash(REVIEWER) and set(RESUME_PINS)=={ORIGINAL_LAUNCH,RESUME_PRIOR,RESUME_LAUNCH,
              RESUME_SCRIPT},"缺少独立续作身份登记")
        self.pins=self.review["verified_sha256"]
        check(type(self.pins) is dict and all(ishash(v) for v in self.pins.values()),"复算指纹")
        check(all(self.pins.get(k)==v for k,v in {**PINS,**RESUME_PINS}.items()),"复算报告与本次冻结版本不符")

    def read(self,p):
        self.stats[p]=state(p)
        raw=p.read_bytes()
        return decode(raw),digest(raw)

    def meta(self,key):
        # No paths are supplied by data files. Only fixed names for aggregate metadata.
        check(key in (BUNDLE,PROTOCOL,TRAIN,POOL,FINAL,ORIGINAL_LAUNCH,RESUME_PRIOR,RESUME_LAUNCH,RESUME_DONE)
              or re.fullmatch(DATA+r"/outputs/(?:probe|collector_[01]|[ACE]_2026100[34]_part[01])\.runtime\.json",key)
              or re.fullmatch(DATA+r"/E_2026100[34]/complete\.json",key)
              or re.fullmatch(r"results/agent_feedback/jobs/"+RUN+r"_(?:probe|collector_[01]|E_2026100[34]|[ACE]_2026100[34]_part[01])\.json",key),"禁止读取逐题输入或未知清单")
        p=self.root
        for s in key.split("/"):
            p=p/s
            check(not p.is_symlink(),"不接受符号链接")
        doc,h=self.read(p)
        check(self.pins[key]==h,"受检清单哈希变化")
        return doc

    def finish(self):
        check(all(state(p)==orig for p,orig in self.stats.items()),"生成期间清单发生变化")

def evidence(tag):
    if tag in ("E_20261003","E_20261004"):
        return f"{DATA}/{tag}/complete.json"
    return f"{DATA}/outputs/{tag}.runtime.json"

def plan(n):
    split=2*(n//2)
    ranges=[(0,split),(split,2*n)] if split else [(0,2*n)]
    spec={"probe":("I",0,8),"collector_0":("I",0,1000),"collector_1":("I",1000,2000)}
    for arm in ARMS:
        for i,(start,stop) in enumerate(ranges):
            spec[f"{arm}_part{i}"]=(arm,start,stop)
    return spec

def source_files(tags):
    refs={DATA+"/"+p for p in ("runtime.json","cohort.json","accepted.states.jsonl",
                               "selected_prompts.json","eligibility.jsonl","outcomes.private.jsonl")}
    for tag in tags:
        refs.update((evidence(tag),f"results/agent_feedback/jobs/{RUN}_{tag}.json"))
    return refs

def identity(m):
    d=m.meta(PROTOCOL)
    match(d,version=VERSION,candidate_size=2000,seed=20261212,arms=list(ARMS),E_sha256=PINS[E_DATA],
          shared_initial="rebuild_20261130_v2/I",source="KQA Pro train only")
    match(d["bootstrap"],seed=20261212,replicates=5000,unit="question with both seeds and conditions")
    match(d["accounting"],project_hours=72,round_hours=18,training_seeds=list(SEEDS))
    match(d["inference"],resume_batch=1,total_turns=24,new_tokens=2048,per_turn=192,context=8192,greedy=True)
    b=m.meta(BUNDLE)
    match(b,version=VERSION)
    check(len(b["prior_jobs"])==104 and all(b["inputs_sha256"][k]==PINS[k] for k in (PROTOCOL,TRAIN,POOL)),"冻结清单引用")
    match(m.meta(POOL),version=VERSION,protocol_sha256=PINS[PROTOCOL],sample_size=2000,exclude_count=12900,
          historical_overlap=0,subset_scoring_permitted=False,questions_sha256=PINS[QUESTIONS],gold_sha256=PINS[GOLD])
    t=m.meta(TRAIN)
    match(t,schema="ace_duplicate_prefix_control_v1",status="ready",arm="E",seeds=list(SEEDS),
          input_tokens_C=9520876,distinct_pairs=418,changed_pairs=413,unchanged_pairs=5,
          supervised_token_sequences_identical=True,input_tokens_matched=False)
    match(t["E"],records=5772,input_tokens=9674986,supervised_tokens=788534,sha256=PINS[E_DATA])
    match(t["counts"],insertions=414,rejections_unmodified=4,repeat_equals_real_action=1)
    return b["inputs_sha256"]

def verify_arms(f,n):
    arms=f["arms"]
    check(set(arms)==set(ARMS),"六个检查点不完整")
    executable=set()
    for a in ARMS:
        check(set(arms[a])=={N,D},"缺少正常或偏离历史")
        for c in (N,D):
            x=arms[a][c]
            extra={"executable_D","correct_reuse"} if c==D and "executable_D" in x else set()
            check(set(x)==METRICS|extra and all(integer(v) for v in x.values()),"单元格字段或计数")
            check(x["rows"]==n and x["correct"]<=x["finished"]<=n,"正确、完成和分母不一致")
            calls=x["continuation_calls"]
            check(x["finished"]+x["invalid_calls"]<=calls<=22*n,"调用次数超过预算")
            check(calls<=x["input_tokens"]<=8191*calls and x["generated_tokens"]<=min(2048*n,192*calls)
                  and x["total_tokens"]==x["input_tokens"]+x["generated_tokens"]<=8192*calls,"接续分词计数不一致")
            if c==D:
                den=x.get("executable_D",0)
                executable.add(den)
                check(x.get("correct_reuse",0)<=min(x["correct"],den)<=n and den<=n,"复用计数")
    check(len(executable)==1,"六个检查点的可执行分歧分母不同")
    return executable.pop()

def point(x,delta,width):
    match(x,delta_pp=float(delta))
    ci=x["ci95_pp"]
    check(type(ci) is list and len(ci)==2 and all(real(v) for v in ci)
          and -width<=ci[0]<=ci[1]<=width,"区间越界或排序错误")

def decision(x):
    l,h=x["ci95_pp"]
    values=[a["delta_pp"] for a in x["seeds"].values()]
    if l>0 and min(values)>0:
        return "C_over_E_on_D"
    if h<0 and max(values)<0:
        return "E_over_C_on_D"
    return "inconclusive_not_equivalence"

def verify_contrasts(f,n):
    cs=f["contrasts"]
    check(set(cs)==set(PAIRS),"组间比较不全")
    for name in PAIRS:
        a,b=name.split("-")
        x=cs[name]
        check(set(x)=={D,N,INTER},"比较缺少一种状态或联合差分")
        for c in (D,N):
            z=x[c]
            check(set(z)=={"delta_pp","ci95_pp","seeds"} and set(z["seeds"])==set(map(str,SEEDS)),"种子不全")
            for s in SEEDS:
                t=z["seeds"][str(s)]
                check(set(t)=={"wins","losses","ties","delta_pp"} and
                      all(integer(t[k]) for k in ("wins","losses","ties")),"配对改正计数")
                w,l=t["wins"],t["losses"]
                aa,bb=(f["arms"][f"{g}_{s}"][c]["correct"] for g in (a,b))
                check(w+l+t["ties"]==n and aa-w==bb-l>=0 and bb+w<=n,"配对边际不一致")
                match(t,delta_pp=100*(w-l)/n)
            point(z,math.fsum(t["delta_pp"] for t in z["seeds"].values())/2,100)
        check(set(x[INTER])=={"delta_pp","ci95_pp"},"差分格式")
        point(x[INTER],x[D]["delta_pp"]-x[N]["delta_pp"],200)
    check(f["decision"]==decision(cs["C-E"][D]),"冻结判定不一致")
    # Pairwise agreement must admit a common binary three-arm table for every seed.
    for s in SEEDS:
        for c in (D,N):
            a,v,e=(f["arms"][f"{g}_{s}"][c]["correct"] for g in "ACE")
            ve=v-cs["C-E"][c]["seeds"][str(s)]["wins"]
            va=v-cs["C-A"][c]["seeds"][str(s)]["wins"]
            ea=e-cs["E-A"][c]["seeds"][str(s)]["wins"]
            lo=max(0,va+ve-v,va+ea-a,ve+ea-e)
            hi=min(va,ve,ea,n-a-v-e+va+ve+ea)
            check(lo<=hi,"三组配对无法来自同一题集")

def verify_resume(m,documents,refs,n):
    chain=m.review["supervision_chain"]
    check(set(documents)==set(ORIGINAL_TAGS+REMAINING_TAGS),"必须恰好保留原批九项和补齐八项")
    match(chain,original_pid=FIRST_PID,resumed_pid=SECOND_PID,prechecked_files=PRECHECKED)
    for key,target in [("old_tags",ORIGINAL_TAGS),("new_tags",REMAINING_TAGS)]:
        check(chain[key]==list(target),"续作分组不符")
    expected_old=sum(end-start for tag,(arm,start,end) in plan(n).items() if tag in ORIGINAL_TAGS and arm!="I")
    check(expected_old==PREVIOUS_ROWS,"续作前保留的接续规模不符")
    launch=m.meta(ORIGINAL_LAUNCH)
    prior=m.meta(RESUME_PRIOR)
    resumed=m.meta(RESUME_LAUNCH)
    done=m.meta(RESUME_DONE)
    match(launch,pid=FIRST_PID,runtime_sha256=refs[DATA+"/runtime.json"])
    check(n==FIXED_PAIRS,"本次恢复登记的固定队列大小不符")
    match(launch,start_ticks=TICKS[0])
    match(prior,schema="ace_idle_transition_review_v1",old_pid=FIRST_PID,old_launch_sha256=m.pins[ORIGINAL_LAUNCH],
          old_tags=list(ORIGINAL_TAGS),new_tags=list(REMAINING_TAGS),prior_scores_inspected=False,
          prior_resume_rows_replayed=PREVIOUS_ROWS)
    match(resumed,pid=SECOND_PID,original_pid=FIRST_PID,start_ticks=TICKS[1],binding=refs[DATA+"/runtime.json"],
          prior_sha256=m.pins[RESUME_PRIOR],script_sha256=m.pins[RESUME_SCRIPT],
          original_launch_sha256=m.pins[ORIGINAL_LAUNCH],remaining_tags=list(REMAINING_TAGS))
    match(done,status="completed",supervisor_pid=SECOND_PID,new_tags=list(REMAINING_TAGS),
          launch_sha256=m.pins[RESUME_LAUNCH],prior_sha256=m.pins[RESUME_PRIOR],final_sha256=m.pins[FINAL])
    check((launch["launched_at"],prior["created_at"],resumed["launched_at"])==FIXED_TIMES,"两次启动记录的时间不符")
    check((chain["original_launch"],chain["registration"],chain["resume_launch"])==FIXED_TIMES and
          done["at"]==chain["completed_at"],"复核报告与续作时间不符")
    expected=source_files(ORIGINAL_TAGS)-{DATA+"/outcomes.private.jsonl"}
    expected.update({ORIGINAL_LAUNCH,ORIGINAL_LOG,BUNDLE,RESUME_SCRIPT})
    expected.update(DATA+"/outputs/"+t+".jsonl" for t in ORIGINAL_TAGS if t not in ("E_20261003","E_20261004"))
    frozen=prior["prior_files_sha256"]
    check(len(frozen)==PRECHECKED and set(frozen)==expected and all(m.pins[k]==v for k,v in frozen.items()),
          "续作前封存的首批记录与复核报告不一致")
    match(prior["budget"],active_workers=0,round_hours=FIXED_OLD_HOURS,project_hours=HISTORY_HOURS+FIXED_OLD_HOURS,
          remaining_seconds=64800.-FIXED_OLD_HOURS*3600)
    match(chain,old_gpu_seconds=FIXED_OLD_HOURS*3600)

    groups=[]
    timeline={}
    for tags,owner,prefix in ((ORIGINAL_TAGS,FIRST_PID,"original"),(REMAINING_TAGS,SECOND_PID,"resumed")):
        start=min(documents[t]["started_at"] for t in tags)
        end=max(documents[t]["finished_at"] for t in tags)
        for tag in tags:
            x=documents[tag]
            match(x,supervisor_pid=owner)
            card=x["gpus"]
            check(type(card) is list and len(card)==1 and integer(card[0]) and card[0]<4, "作业设备不符")
            timeline.setdefault(card[0],[]).append((x["started_at"],x["finished_at"]))
        seconds=math.fsum(documents[t]["finished_at"]-documents[t]["started_at"] for t in tags)
        clock="old_gpu_seconds" if owner==FIRST_PID else "resumed_gpu_seconds"
        check(equal(chain[clock],float(seconds)) and chain[prefix+"_first_start"]==start
              and chain[prefix+"_last_finish"]==end,"两阶段运行时间或机时归属不符")
        groups.append({"jobs":len(tags),"gpu_seconds":seconds})
    first_wave=("collector_0","collector_1","E_20261003","E_20261004")
    check(documents["probe"]["finished_at"]<=min(documents[t]["started_at"] for t in first_wave)
          and max(documents[t]["finished_at"] for t in first_wave)<=min(documents[t]["started_at"] for t in documents if "_part" in t),
          "采集、训练和接续时间不符")
    waves=[documents[t] for t in REMAINING_TAGS]
    starts=[j["started_at"] for j in waves]
    check([j["gpus"] for j in waves]==[[0],[1],[2],[3]]*2 and starts==sorted(starts)
          and max(j["finished_at"] for j in waves[:4])<=min(starts[4:]),"续作两批设备分配或顺序不符")
    for periods in timeline.values():
        ordered=sorted(periods)
        check(all(x[1]<=y[0] for x,y in zip(ordered,ordered[1:])),"同一设备分配时间重叠")
    chronology=("original_launch","original_first_start","original_last_finish","registration",
                "resume_launch","resumed_first_start","resumed_last_finish","completed_at")
    check(all(real(chain[k]) for k in chronology) and all(chain[a]<=chain[b] for a,b in zip(chronology,chronology[1:])),
          "首批、续作登记和完成时间不符")
    check(equal(m.review["gpu_seconds"],math.fsum(x["gpu_seconds"] for x in groups)),"分段机时合计不符")
    return {"profile":"resume_01","completed_before_pause":groups[0],"after_restart":groups[1],
            "retained_continuations_before_pause":expected_old,"new_continuations_after_restart":12*n-expected_old,
            "prechecked_files":PRECHECKED,"single_combined_budget":True}

def verify_jobs(m,f,n,source):
    review=m.review
    jobs=review["costs_by_job_seconds"]
    tags=plan(n)
    trainers=[f"E_{s}" for s in SEEDS]
    check(set(jobs)==set(tags)|set(trainers) and all(real(v) and v>0 for v in jobs.values()),"作业集合或计时错误")
    match(review,jobs=len(jobs))
    refs=f["source_hashes"]
    check(set(refs)==source_files(jobs) and all(m.pins[k]==v for k,v in refs.items()),"终态证据链不完整")
    docs={}
    for tag,seconds in jobs.items():
        counter=m.meta(f"results/agent_feedback/jobs/{RUN}_{tag}.json")
        match(counter,name=RUN+"_"+tag,status="completed",returncode=0,binding=refs[DATA+"/runtime.json"],
              output_sha256=refs[evidence(tag)],gpu_seconds=float(seconds))
        check(real(counter["finished_at"]) and real(counter["started_at"])
              and equal(counter["finished_at"]-counter["started_at"],float(seconds)), "分项 GPU 时长与终态不符")
        docs[tag]=counter
    phases=verify_resume(m,docs,refs,n)
    hashes=dict(STATIC)
    for tag in trainers:
        meta=m.meta(evidence(tag))
        match(meta,arm="E",status="completed",seed=int(tag[2:]),manifest_sha256=PINS[TRAIN],
              entry_sha256=source["experiments/recovery_ace/training.py"])
        for key,h in meta["files_sha256"].items():
            check(m.pins[f"{DATA}/{tag}/{key}"]==h,"训练产物与复核清单不一致")
        hashes[tag]=meta["files_sha256"]["model/adapter_model.safetensors"]
    check(len(set(hashes.values()))==7,"重复权重")
    totals={a:Counter() for a in ARMS}
    for tag,(arm,start,stop) in tags.items():
        meta=m.meta(evidence(tag))
        resume=arm!="I"
        pred=f"{DATA}/outputs/{tag}.jsonl"
        key=DATA+"/accepted.states.jsonl" if resume else (PROBE if tag=="probe" else QUESTIONS)
        match(meta,schema="ace_inference_v1",status="completed",evidence_kind="real_model",arm=arm,
              mode="resume" if resume else "collect",start=start,stop=stop,selected_rows=stop-start,
              source_rows=2*n if resume else (8 if tag=="probe" else 2000),
              input_sha256=m.pins[key],adapter_sha256=hashes[arm],predictions_sha256=m.pins[pred],
              worker_sha256=source["experiments/recovery_ace/infer.py"],do_sample=False,training=False,gold_opened=False)
        match(meta["totals"],rows=stop-start)
        if resume:
            match(meta,cohort_sha256=m.pins[DATA+"/selected_prompts.json"])
            for k in METRICS-{"finished","correct"}:
                num=meta["totals"][k]
                check(integer(num),"分片成本计数")
                totals[arm][k]+=num
    for a,acc in totals.items():
        for k,v in acc.items():
            check(v==sum(f["arms"][a][c][k] for c in (D,N)),"状态成本与分片合计不符")
    total=math.fsum(jobs.values())
    check(total<=64800 and HISTORY_HOURS+total/3600<=72,"超过冻结额度")
    match(review,gpu_seconds=total)
    match(f["budget"],active_workers=0,project_hours=HISTORY_HOURS+total/3600,round_hours=total/3600,
          remaining_seconds=min(64800-total,(72-HISTORY_HOURS)*3600-total))
    return {"supervision":phases,"probe":jobs["probe"],"collection":jobs["collector_0"]+jobs["collector_1"],
            "training":{t:jobs[t] for t in trainers},
            "resumption":{a:math.fsum(v for k,v in jobs.items() if k.startswith(a+"_part")) for a in ARMS},
            "round":total,"project_hours":f["budget"]["project_hours"]}

def release(m):
    f=m.meta(FINAL)
    match(f,status="complete",primary="C-E.divergent",unit="question",resamples=5000,seed=20261212,all_six_replayed=True,
          conditional_on="these checkpoints and eligible I failures")
    r=m.review
    n=f["questions"]
    elig=r["eligible_pairs"]
    check(integer(elig) and 1<=elig<=2000 and integer(n) and n==min(elig,300),"实际分母与顺序上限不符")
    match(f,continuations=12*n,excluded_by_ordered_cap=elig-n)
    match(r,selected_pairs=n,retained_continuations=12*n,decision=f["decision"],arm_totals=f["arms"],
          contrasts=f["contrasts"],budget=f["budget"])
    counts=f["counts"]
    check(set(counts)<=set(REASONS) and all(integer(x) for x in counts.values())
          and sum(counts.values())==2000 and counts["accepted"]==elig,"题池流转不完整")
    source=identity(m)
    den=verify_arms(f,n)
    verify_contrasts(f,n)
    jobs=verify_jobs(m,f,n,source)
    m.finish()
    return {"schema":"ace_chapter_tables_resume_01_v1","study":VERSION,"primary":"C-E.divergent",
            "decision":f["decision"],"pool":2000,"eligible_pairs":elig,"excluded_by_cap":elig-n,
            "selected_pairs":n,"retained_continuations":12*n,"executable_D":den,"counts":counts,
            "arm_totals":f["arms"],"contrasts":f["contrasts"],"gpu_allocation_seconds":jobs,
            "training_E_per_seed":{"records":5772,"input_tokens":9674986,"supervised_tokens":788534},
            "bootstrap":{"draws":5000,"seed":20261212,"unit":"question, both seeds and conditions","ci":"percentile 95%"},
            "trace":{"postflight_resumed_sha256":REVIEWER,"review_sha256":m.review_hash,"generator_sha256":digest(Path(__file__).read_bytes()),
                     "resumed_evidence_sha256":{**RESUME_PINS,RESUME_DONE:m.pins[RESUME_DONE],ORIGINAL_LOG:m.pins[ORIGINAL_LOG]},
                     "manifests_sha256":{k:m.pins[k] for k in (BUNDLE,PROTOCOL,POOL,TRAIN,FINAL)}},
            "scope":"Verified aggregate tables only. No predictions, model weights, row-level scores, retokenization or generation."}

def short(arm):
    return arm[0]+str(SEEDS.index(int(arm[2:]))+1)

def signed(x):
    if 0<abs(x)<.0005:
        return f"{x:+.4g}"
    return f"{x:+.3f}" if x else "0.000"

def interval(x):
    return "["+", ".join(signed(v) for v in x["ci95_pp"])+"]"

def ratio(x,n):
    return f"{100*x/n:.2f}%" if n else "无可用分母"

def blocks(s):
    n=s["selected_pairs"]
    elig=s["eligible_pairs"]
    den=s["executable_D"]
    arms=s["arm_totals"]
    cs=s["contrasts"]
    pri=cs["C-E"][D]
    b=s["gpu_allocation_seconds"]
    name={D:"偏离",N:"正常",INTER:"偏离减正常"}
    def average(letter,c):
        return ratio(sum(arms[f"{letter}_{seed}"][c]["correct"] for seed in SEEDS),2*n)
    yield ("heading","真实分歧与重复动作的同状态接续对照")
    yield ("p",f"在偏离历史下，真实分歧组 C 的两种子平均准确率为 {average('C',D)}，重复动作组 E 为 {average('E',D)}。"
           f"主要比较 C 减 E 的差值为 {signed(pri['delta_pp'])} 个百分点，题级配对 95% 区间为 {interval(pri)}。"
           +DIRECTIONS[s["decision"]])
    yield ("sub","训练干预与固定评价队列")
    yield ("p","三组从同一重建初始模型 I 出发。A 从共同成功前缀继续训练，C 保留实际分歧及反馈，"
           "E 在分歧可执行时重复前缀的最后一步并取得实际工具反馈。418 对材料中，414 对可替换，"
           "其中 1 对的重复动作恰好与原动作相同。另有 4 对被拒绝的分歧保持原样，实际改变 413 对。"
           "C 和 E 的监督目标序列相同，每个种子均监督 788,534 个 token，完整训练输入分别为 9,520,876 和 9,674,986 个 token。"
           "本轮复用已有 A 和 C 检查点，新增训练两个 E 检查点。")
    yield ("p",f"从 KQA Pro 公开训练划分中排除官方验证集精确重复组和已使用的 12,900 个问题或程序分组后，另抽取 2,000 个候选问题。"
           f"I 自由执行后有 {2000-s['counts'].get('free_run_answer_correct',0):,} 道未答对。"
           f"其中 {elig:,} 道通过构造、回放和预算检查，按冻结顺序最多取 300 道，"
           f"因上限未纳入 {elig-n:,} 道，最终固定 {n:,} 道。每题在六个检查点上分别从两种历史接续，共 {12*n:,} 条记录。"
           "分母是这批入选问题，答错和未提交均保留。")
    phases=b["supervision"]
    yield ("p",f"正式实验共安排 17 项作业。首批 9 项完成后，控制器在下一批启动前的设备空闲检查处停止。"
           f"核对已有文件并重放 {phases['retained_continuations_before_pause']:,} 条接续记录后，第二次调度仅补齐尚未启动的 8 项作业。"
           "两次调度沿用同一队列、预测分片和预算，不重复计入已有作业。")
    yield ("p","正常历史 N 止于共同成功前缀。偏离历史 D 在此前缀后保留 I 的下一次实际分歧及反馈。"
           "六个检查点在同一题和同一条件下接手相同状态，E 在评价时同样接收实际分歧。若前缀有 k 步，"
           "两种条件均再允许 23 减 k 次调用，额外生成上限为 2,048 个 token。下标 1、2 分别代表续训种子 20261003、20261004。")
    yield ("table","六个检查点在两种历史下的作答表现",
           ["模型","历史","正确数","准确率","完成数","完成率","接续调用","无效调用"],
           [[short(a),name[c],str(x["correct"]),ratio(x["correct"],n),str(x["finished"]),ratio(x["finished"],n),
             f"{x['continuation_calls']:,}",f"{x['invalid_calls']:,}"] for a in ARMS for c in (N,D) for x in [arms[a][c]]])
    yield ("p","完成指正式提交了预测，完成的回答仍可能错误。接续调用和无效调用均仅统计交接后的操作，按整批问题累计。")
    yield ("sub","题级配对增量和状态差分")
    yield ("p","比较符号 X−Y 表示把 Y 换成 X。每题先对两个续训种子的正确性差求平均，再跨题取平均并乘 100。"
           "状态差分由同一题的偏离增量减去正常增量。以题为单位联合保留两个种子和两种历史，"
           "按随机种子 20261212 有放回重采样 5,000 次，取百分位 95% 区间。判定使用未舍入数值。")
    yield ("table","各组间准确率差及状态差分，单位为百分点",
           ["比较","条件","双种子均值","配对 95% 区间"],
           [[g,name[c],signed(z["delta_pp"]),interval(z)] for g in PAIRS for c in (D,N,INTER) for z in [cs[g][c]]])
    yield ("p","只有偏离条件的 C−E 是主比较。区间整体高于零且两种子均为正才支持 C，整体低于零且两种子均为负才支持 E，其他情形均保留不确定性。"
           "其他对照和状态差分用于补充解释。区间针对固定检查点下的题目抽样波动，未校正多重比较。")
    yield ("table","同题改正、退步和持平次数，单种子差以百分点计",
           ["比较","历史","种子","改正","退步","持平","准确率差"],
           [[g,name[c],str(i+1),str(v["wins"]),str(v["losses"]),str(v["ties"]),signed(v["delta_pp"])]
            for g in PAIRS for c in (D,N) for i,seed in enumerate(SEEDS) for v in [cs[g][c]["seeds"][str(seed)]]])
    yield ("p","改正表示 Y 答错而 X 答对，退步表示 Y 答对而 X 答错，持平包括都答对和都答错。"
           "单种子列报告配对点估计。双种子联合区间直接来自题级重采样，状态差分的区间同样按题计算。")
    yield ("sub","正确答案中的前缀复用")
    yield ("p",f"在 {n} 个偏离状态中，{den} 个分歧调用产生了可用结果，另有 {n-den} 个没有新增结果。"
           "对前一组，检查提交句柄的显式依赖是否使用至少一个共同前缀结果且绕开分歧新增结果。"
           "下列联合事件还要求答案正确，分母包括该组中未提交和答错的接续。")
    if den:
        yield ("table","偏离后答对且复用前缀、绕开新增结果的次数",
               ["模型","可执行分歧题数","联合事件数","发生率"],
               [[short(a),str(den),str(arms[a][D]["correct_reuse"]),ratio(arms[a][D]["correct_reuse"],den)] for a in ARMS])
    else:
        yield ("p","没有产生可用结果的分歧，该指标无法估计。")
    yield ("p","该判据描述已提交程序的依赖来源。它不能辨别模型是否注意到某条反馈，也无法排除遗漏条件却恰好答对的情况。")
    yield ("sub","接续成本与本轮计算用量")
    yield ("table","六个检查点的累计接续 token 与题均总量",
           ["模型","历史","输入","生成","总计","题均总量"],
           [[short(a),name[c],f"{x['input_tokens']:,}",f"{x['generated_tokens']:,}",f"{x['total_tokens']:,}",
             f"{x['total_tokens']/n:,.1f}"] for a in ARMS for c in (N,D) for x in [arms[a][c]]])
    h=lambda seconds:f"{seconds/3600:.5f}"
    yield ("p","接续输入按轮累计，包含重复呈现的完整历史。这里的 token 数只统计评价阶段的接续，"
           "未计入训练语料、初始模型采集或启动探针。生成量和输入量都不能直接换算成实际时延或货币费用。")
    rows=[["启动探针",h(b["probe"])],["初始模型采集",h(b["collection"])]]
    rows.extend([short(a)+" 续训",h(v)] for a,v in b["training"].items())
    rows.extend([short(a)+" 接续评价",h(v)] for a,v in b["resumption"].items())
    rows.append(["本轮合计",h(b["round"])])
    yield ("table","本轮各阶段累计分配时长",["阶段","GPU 小时"],rows)
    yield ("p",f"按调度阶段拆分，首次调度与续作分别使用 {h(phases['completed_before_pause']['gpu_seconds'])} 和 "
           f"{h(phases['after_restart']['gpu_seconds'])} GPU 小时。这是对表内相同作业的另一种分组，不能重复相加。")
    yield ("p",f"本轮两次 E 续训合计 {h(sum(b['training'].values()))} GPU 小时，"
           f"六个检查点的接续评价合计 {h(sum(b['resumption'].values()))} GPU 小时。"
           f"本轮作业共 {h(b['round'])} GPU 小时，限额为 18 GPU 小时。加上冻结历史账本的 {HISTORY_HOURS:.5f} GPU 小时，"
           f"项目累计 {b['project_hours']:.5f} GPU 小时，限额为 72 GPU 小时。并行作业分别累计，分项舍入后可能与总计略有出入。")
    yield ("p","本次结论限于同一基座、同一基准和重建初始模型失败后可构造的固定队列。"
           "重复一步只代表一种冗余操作，输入长度也随干预变化。该比较不能单独识别所有真实反馈的因果作用或推断跨任务泛化。")

def tex(text):
    # Only fixed prose and validated numeric fields can reach here.
    return (str(text).replace("&",r"\&").replace("%",r"\%").replace("_",r"\_")
            .replace("−",r"\ensuremath{-}").replace("<",r"\ensuremath{<}"))

def render(s):
    md,latex=[],[]
    for block in blocks(s):
        item,content,*rest=block
        if item=="heading":
            md.append("# "+content)
            latex.append(r"\section{"+tex(content)+r"}\label{sec:ace-frozen-contrast}")
        elif item=="sub":
            md.append("## "+content)
            latex.append(r"\subsection{"+tex(content)+"}")
        elif item=="p":
            md.append(content)
            latex.append(tex(content))
        else:
            heads,rows=rest
            md.append("**"+content+"**\n\n"+"\n".join("| "+" | ".join(line)+" |" for line in
                      [heads,["---"]+["---:"]*(len(heads)-1),*rows]))
            tab=[r"\begin{table}[!htbp]",r"\centering\small\setlength{\tabcolsep}{4pt}",
                 r"\caption{"+tex(content)+"}",r"\begin{tabular}{@{}l"+"r"*(len(heads)-1)+r"@{}}",r"\hline",
                 " & ".join(map(tex,heads))+r" \\",r"\hline"]
            tab.extend(" & ".join(map(tex,line))+r" \\" for line in rows)
            tab.extend([r"\hline",r"\end{tabular}",r"\end{table}"])
            latex.append("\n".join(tab))
    md.append("## 候选池去向与核验范围")
    md.append("按互斥原因统计。通过准入的题目还需应用顺序上限，未入选题不参与六臂比较。")
    md.append("| 类别 | 题数 |\n|---|---:|\n"+"\n".join(
        f"| {label} | {s['counts'][key]} |" for key,label in REASONS.items() if key in s["counts"]))
    md.append("两次调度的身份、计时和分片归属通过续作专用复核，控制器记录六臂均已重放。独立复核器逐题复算评分、区间与成本，未再次执行知识库或分词。"
              "表格生成器只读取摘要与封存元数据，核对复算版本、输入指纹、完整计数和冻结决策。"
              "逐题核验以独立复核报告为准。")
    md.append("本稿使用双控制器登记版本 "+chr(96)+"ace_independent_recount_resume_01_v1"+chr(96)+
              "。续作前 34 项封存指纹及两阶段作业归属均通过交叉核对。续作复核脚本 SHA-256 为 "+chr(96)+REVIEWER+chr(96)+"。")
    md.append("复核 JSON 的 SHA-256 为 "+chr(96)+s["trace"]["review_sha256"]+chr(96)+"。终态 JSON 的 SHA-256 为 "+
              chr(96)+s["trace"]["manifests_sha256"][FINAL]+chr(96)+"。")
    return "\n\n".join(md)+"\n","\n\n".join(latex)+"\n"

def publish(mirror,review,out):
    out=Path(out)
    check(not (out.exists() or out.is_symlink()) and out.parent.is_dir()
          and not out.resolve().is_relative_to(Path(mirror).resolve()),"请在镜像外指定尚不存在的输出目录")
    inputs=Inputs(mirror,review)
    s=release(inputs)
    md,latex=render(s)
    wrapper=(r"\documentclass[UTF8,a4paper,11pt,fontset=fandol]{ctexart}"+"\n"
             r"\usepackage[margin=2.5cm]{geometry}"+"\n"+r"\begin{document}"+"\n"
             r"\input{chapter4_ace.tex}"+"\n"+r"\end{document}"+"\n")
    files={"summary.json":json.dumps(s,ensure_ascii=False,indent=2,allow_nan=False)+"\n","REPORT.md":md,
           "chapter4_ace.tex":latex,"preview.tex":wrapper}
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        tmp=Path(stage)/"ready"
        tmp.mkdir()
        for k,v in files.items():
            (tmp/k).write_text(v,encoding="utf-8")
        inputs.finish()
        check(not (out.exists() or out.is_symlink()),"输出目录已经存在")
        tmp.rename(out)

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for flag in ("mirror","review","out"):
        p.add_argument("--"+flag,required=True,type=Path)
    args=p.parse_args()
    try:
        publish(**vars(args))
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,OSError,IndexError,RecursionError) as e:
        print("未导出表格。"+(str(e) if isinstance(e,Invalid) else "请核对输入类型、权限与清单完整性。"),file=sys.stderr)
        return 1
    print("双控制器终态汇总与独立复核一致，已生成表格。")
    return 0

if __name__=="__main__":
    sys.exit(main())
