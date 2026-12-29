"""Read-only independent review of ACE v1. No model imports or inference.

Only the ID prefix of each new question is parsed. The new reference file, the
full KQA raw train/validation labels, and domain data are never opened. Run
with the already-installed tokenizers 0.23.2 interpreter from any directory.
"""
import argparse
import ast
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import statistics
import tokenizers

R = Path("results/agent_feedback")
B = R/"rebuild_20261130_v2"
D = Path("data/agent_feedback")
NEW = Path("data/ace_20261212_v1")
T = NEW/"training"
P = R/"ace_20261212_v1"
ACE = Path("experiments/recovery_ace")
HASHES = {
    P/"pool_manifest.json":"dc3ff9b19b3d43eee8f2a5504debfbd578eaf4b5fcd970c700fce275f81596b1",
    P/"protocol.json":"abaa36789a63614b667cf073270a0a363a0a54c605d7f434a31504861be452bd",
    T/"E.jsonl":"b26964bbba361c41813f267fa544968e42a507b821c90870c543bdfb4eeae2e2",
    D/"continuation/C.jsonl":"58b7360b5c3f58db6c669075a5541888d011556a496ede2171aa4d24978fb48d",
    D/"recovery.recovery.jsonl":"291924523abce59dd5579a265c7574cdf8499af7487066594fe55f66e979df88",
    D/"recovery.clean.jsonl":"397f59576605643e3a360333d7dfa88f319f00b7e0c296e9f02f416c75355961",
    B/"plan.json":"c453f4185fe5f48b43494e8c579ffb411dac87ceb774ff9f852e2cb2757b6bfe",
    ACE/"training.py":"1090706b54b2fa6755f5aecd621329b3d61f68954510f2b02df2d1bf47e0f758",
}
def ensure(ok, msg="Independent check failed"):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open("rb") as f:
        for line in f:
            yield json.loads(line)


def check_protocol(root, meta):
    protocol = load(root/P/"protocol.json")
    frozen = load(root/P/"pool_manifest.json")
    ensure(frozen["protocol_sha256"] == sha(root/P/"protocol.json"))
    ensure(frozen["builder_sha256"] == sha(root/ACE/"protocol.py"))
    ensure(protocol["E_sha256"] == meta["E"]["sha256"] == HASHES[T/"E.jsonl"])
    ensure(protocol["candidate_size"] == frozen["sample_size"] == 2000)
    ensure(protocol["seed"] == 20261212 and protocol["accounting"] ==
           dict(project_hours=72,round_hours=18,training_seeds=[20261003,20261004]))
    ensure(protocol["primary"].startswith("D accuracy C minus E") and "300" in protocol["include"])
    ensure(protocol["arms"]==[f"{arm}_{seed}" for arm in "ACE" for seed in [20261003,20261004]])
    ensure(protocol["inference"] == dict(resume_batch=1,total_turns=24,
            remaining_turns="23 - successful prefix length",new_tokens=2048,per_turn=192,context=8192,greedy=True))
    ensure(frozen["subset_scoring_permitted"] is False)
    prior = {}
    allowed = ["results/condition_consistency/data_check/split_manifest.json",
               "results/condition_consistency/query_repair/split_manifest.json",
               "results/agent_feedback/split_manifest.json",
               "results/agent_feedback/same_state_v1/pool_manifest.json"]
    ensure(set(frozen["historical_manifests"]) == set(allowed))
    for i, name in enumerate(allowed):
        ensure(sha(root/name) == frozen["historical_manifests"][name])
        history=load(root/name)
        if i==0:
            ids={f"train:{n}" for part in history["splits"].values() for n in part["indices"]}
        elif i==3:
            ids=set(history["ids"])
        else:
            ids={k for part in history["splits"].values() for k in part["ids"]}
        prior[name]=ids
    used=set.union(*prior.values())
    ensure(len(used)==12900 and frozen["exclude_count"]==len(used))
    ensure(len(prior[allowed[3]])==2400 and len(set.union(*(prior[k] for k in allowed[:3])))==10500)
    # Never decode the question, read any reference file or display individual IDs.
    fresh=[]
    h=hashlib.sha256()
    with (root/NEW/"pool/pool.questions.jsonl").open("rb") as f:
        for line in f:
            h.update(line)
            prefix=re.match(br'^\{"id":\s*"(train:[0-9]+)",\s*"question":',line)
            ensure(prefix, "Unexpected question ID header")
            fresh.append(prefix[1].decode('ascii'))
    ensure(len(set(fresh))==len(fresh)==2000 and set(fresh).isdisjoint(used))
    ensure(h.hexdigest()==frozen["questions_sha256"])
    seq=[int(x[6:]) for x in fresh]
    ensure(hashlib.sha256(json.dumps(seq).encode()).hexdigest()==frozen["id_sequence_sha256"])
    return {"cohort_size":len(fresh),"prior_union":len(used),"prior_by_manifest":{n:len(v) for n,v in prior.items()},
            "direct_id_overlap":len(used.intersection(fresh)), "questions_sha256_verified":True,
            "id_order_sha256_verified":True,"new_labels_accessed":False, "raw_component_grouping_recomputed":False,
            "new_question_text_decoded":False, "primary":"D accuracy, C minus E","cap_pairs":300}


def identity(root, meta):
    pins={**meta["inputs_sha256"],**meta["training_model_pins_sha256"]}
    for key, expected in pins.items():
        path=Path(key)
        ensure(not path.is_absolute() and ".." not in path.parts and not key.startswith(str(NEW)))
        ensure(path.parts[0] in {"models","results","data","datasets","scripts","external","experiments"})
        ensure(sha(root/path)==expected, "Training pin differs: "+key)
    plan=load(root/B/"plan.json")
    for p,h in plan['inputs_sha256'].items():
        if p.startswith("models/") or p.startswith("experiments/agent_feedback/"):
            ensure(pins[p]==h)
    tree=ast.parse((root/ACE/"infer.py").read_text())
    constants={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
           and isinstance(n.targets[0],ast.Name) and n.targets[0].id in {"REBUILT","CONFIG_SHA","BASE_MANIFEST_SHA"}}
    ensure(constants["BASE_MANIFEST_SHA"]==sha(root/B/"plan.json"))
    names={"I":"I","A_20261003":"A1","A_20261004":"A2","C_20261003":"C1","C_20261004":"C2"}
    for arm,short in names.items():
        directory=root/B/short
        ensure(sha(directory/"model/adapter_model.safetensors")==constants["REBUILT"][arm])
        ensure(sha(directory/"model/adapter_config.json")==constants["CONFIG_SHA"])
        ack=load(root/B/"backup_acks"/(short+".json"))
        ensure(ack["verified"] and ack["artifact_manifest_sha256"]==sha(directory/"artifact_manifest.json"))
        for x in load(directory/"artifact_manifest.json")["files"]:
            ensure(sha(directory/x["path"])==x["sha256"])
        if arm!="I":
            inputs=load(directory/"input_manifest.json")
            cfg=inputs['config']
            ensure(cfg['adapter']==str(B/"I/model") and cfg['seed']==int(arm[2:]) and cfg["epochs"]==1
                   and cfg["learning_rate"]==.0001 and cfg["max_length"]==8192 and cfg["batch_size"]==2
                   and cfg["accumulation"]==8 and cfg["pretokenized"] and not cfg["program"])
            ensure(inputs['continuation']['adapter_weights_sha256']==constants['REBUILT']['I'])
    return {"training_pins_checked":len(pins),"prior_model_manifests_verified":5,
            "rebuilt_model_files_checked":45,"base_and_reconstructed_identity_match":True,
            "training_py_sha256":sha(root/ACE/"training.py"),"infer_py_sha256":sha(root/ACE/"infer.py"),
            "original_trainer_sha256":sha(root/"experiments/agent_feedback/train_sft.py")}


def wrapped(msg):
    if msg["role"]=="tool":
        body="user\n<tool_response>\n"+msg["content"]+"\n</tool_response>"
    else:
        body=msg["role"]+"\n"+msg["content"]
    return "<|im_start|>"+body+"<|im_end|>\n"


def reconstruct(c, clean, tokenizer):
    """Independent intervention from the ordinary and recovery event histories."""
    hist=deepcopy(c['messages'])
    k=c['selection']['shared_prefix_calls']
    events=c['events']
    good=events[k]['observation']['ok']
    ensure(c['id']==clean['id']==c['pair_id'] and c['correct'] and clean['correct'])
    ensure(c['prediction']==clean['prediction'] and k>=1 and c['selection']['divergence_call_index']==k)
    ensure(events[:k]==clean['events'][:k] and len(events)==len(clean['events'])+1)
    ensure(hist[:2+2*k]==clean['messages'][:2+2*k])
    ensure(not any(c['supervise'][:4+2*k]) and c['supervise'][4+2*k:]==clean['supervise'][2+2*k:])
    shift=lambda i:i+int(good and i>=k)
    mapping={str(i):shift(i) for i in range(len(clean['events'])-1)}
    ensure(mapping==c['reference_handle_map'])
    for pos,event in enumerate(events):
        ensure(json.loads(hist[3+2*pos]['content'])==event['observation'])
        ensure(c['supervise'][2+2*pos] == (pos>k) and not c['supervise'][3+2*pos])
        if pos!=k:
            base=deepcopy(clean['events'][pos-int(pos>k)])
            args=base['arguments']
            if base['tool']=='step':
                args['dependencies']=list(map(shift,args['dependencies']))
                base['observation']['handle']=shift(base['observation']['handle'])
            else:
                ensure(base['tool']=='finish')
                args['answer_handle']=shift(args['answer_handle'])
            ensure(base==event,"Non-divergent event or handle mismatch")
            call=json.loads(hist[2+pos*2]['content'].split('<tool_call>')[1].split('</tool_call>')[0])
            ensure(call=={"name":event["tool"],"arguments":args})
    ensure(events[-1]['tool']=='finish' and events[-1]['observation']['ok'])
    ensure(c['supervise'][-1] and hist[-1]['content']=='Done.')
    if good:
        ensure(events[k]['observation']['handle']==k and events[k-1]['observation']['handle']==k-1)
        previous=deepcopy(events[k-1]['observation'])
        previous['handle']=k
        hist[2+2*k]=deepcopy(hist[2*k])
        hist[3+2*k]={"role":"tool","content":json.dumps(previous,ensure_ascii=False,separators=(',',':'))}
        ensure(all(i<k-1 for i in events[k-1]['arguments']['dependencies']))
        ensure(hist[4+2*k:]==c['messages'][4+2*k:])
    def encode(messages):
        ids=[];spans=[]
        for i,m in enumerate(messages[1:],1):
            before=len(ids)
            encoded=tokenizer.encode(wrapped(m),add_special_tokens=False).ids
            ids.extend(encoded)
            if c["supervise"][i]:
                ensure(m["role"]=="assistant")
                spans.append((i,before+len(tokenizer.encode("<|im_start|>assistant\n",add_special_tokens=False).ids),len(ids)))
        return ids,spans
    return good, encode(c['messages']), encode(hist)


def check_row(row, expected=None):
    ids,labels,spans=row["input_ids"],row["labels"],row["spans"]
    ensure(0<len(ids)==len(labels)<=8192)
    ensure(all(type(t) is int and t>=0 for t in ids))
    ensure(all(type(y) is int and y in (-100,x) for x,y in zip(ids,labels)))
    n=row["supervised_token_cap"]
    target=[y for y in labels if y!=-100]
    ensure(len(target)==n==row["supervised_tokens"]>0)
    ensure(row['supervised_tokens_before_cap']==n+row['masked_by_budget'])
    if expected is not None:
        tail, positions=expected
        offset=len(ids)-len(tail)
        ensure(offset>0 and ids[offset:]==tail,"Decoded conversation differs")
        remain=n; pred=[]
        for mi,i,j in positions:
            end=min(j,i+remain)
            if end>i:
                pred.append([mi,offset+i,offset+end])
                remain-=end-i
        ensure(remain==0 and spans==pred and sum(j-i for m,i,j in positions)==row["supervised_tokens_before_cap"])
    predicted=[-100]*len(ids)
    pos=0
    for m,i,j in spans:
        ensure(pos<=i<j<=len(ids))
        predicted[i:j]=ids[i:j]
        pos=j
    ensure(predicted==labels,"Incorrect sign, mask, or span")
    return target


def compare(root, meta):
    tk=tokenizers.Tokenizer.from_file(str(root/"models/qwen2.5-3b-instruct/tokenizer.json"))
    clean={r['id']:r for r in rows(root/D/"recovery.clean.jsonl")}
    ensure(len(clean)==418)
    builds={}
    for c in rows(root/D/"recovery.recovery.jsonl"):
        ensure(c["id"] not in builds)
        builds[c["id"]]=reconstruct(c,clean[c["id"]],tk)
    ensure(set(clean)==set(builds))
    totals=Counter()
    seen=Counter()
    cycles={i:set() for i in builds}
    changed=set()
    by_id={}
    longest=0
    with (root/D/"continuation/C.jsonl").open("rb") as a, (root/T/"E.jsonl").open("rb") as b:
        for idx,(left,right) in enumerate(zip(a,b,strict=True)):
            c,e=json.loads(left),json.loads(right)
            ensure(c['id']==f'continuation:{idx:07d}')
            ensure(set(c)==set(e))
            for key in c.keys()-{'input_ids','labels','spans'}:
                ensure(c[key]==e[key])
            q=c['source_id']
            if c['kind']=='ordinary':
                ensure(left==right)
                targets=check_row(e)
                totals["ordinary_identical_bytes"]+=1
            else:
                ensure(c["kind"]=="paired_suffix")
                good,old,new=builds[q]
                ensure(c["pool_cycle"] not in cycles[q])
                cycles[q].add(c["pool_cycle"])
                seen[q]+=1
                targets=check_row(e,new)
                ensure(targets==check_row(c,old))
                off=len(c['input_ids'])-len(old[0])
                ensure(off==len(e['input_ids'])-len(new[0]))
                ensure(c["input_ids"][:off]==e["input_ids"][:off])
                if c['input_ids']!=e['input_ids']:
                    ensure(good)
                    changed.add(q)
                    totals["changed_paired_rows"]+=1
                    by_id[q]=len(e["input_ids"])-len(c["input_ids"])
                else:
                    ensure(left==right)
                    totals["unchanged_paired_rows"]+=1
            longest=max(longest,len(e["input_ids"]))
            totals["rows"]+=1
            totals[c["kind"]+"_targets"]+=len(targets)
            totals["C_input_tokens"]+=len(c["input_ids"])
            totals["E_input_tokens"]+=len(e["input_ids"])
            totals["masked_by_budget"]+=e['masked_by_budget']
    ensure(set(seen)==set(builds))
    ensure(all(cycles[q]==set(range(n)) for q,n in seen.items()))
    totals.update({"unique_paired":len(seen),"unique_changed":len(changed),
                   "unique_rejected_unchanged":sum(not t[0] for t in builds.values()),
                   "longest_E":longest, "total_targets":totals["ordinary_targets"]+totals["paired_suffix_targets"]})
    measure={"rows":5772,"ordinary_identical_bytes":2486,"changed_paired_rows":3246,"unchanged_paired_rows":40,
             "unique_paired":418,"unique_changed":413,"unique_rejected_unchanged":4,"C_input_tokens":9520876,
             "E_input_tokens":9674986,"total_targets":788534,"ordinary_targets":394267,
             "paired_suffix_targets":394267,"masked_by_budget":321,"longest_E":3456}
    ensure(dict(totals)==measure)
    ensure(Counter(seen.values())==Counter({7:58,8:360}))
    ensure([min(by_id.values()),statistics.median(by_id.values()),max(by_id.values())]==meta["changed_pair_token_delta_min_median_max"])
    ensure([totals[a] for a in ('rows','longest_E','total_targets','E_input_tokens')]==
           [meta["E"][k] for k in ('records','max_input_length','supervised_tokens','input_tokens')])
    return {**totals,"reuse_histogram":dict(Counter(seen.values())),"E_vs_C_input_pct":100*(totals["E_input_tokens"]/totals["C_input_tokens"]-1)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    root=args.root.resolve(strict=True)
    ensure(not args.out.resolve().is_relative_to(root))
    ensure(tokenizers.__version__=="0.23.2")
    for path,pin in HASHES.items():
        ensure(sha(root/path)==pin,"Changed input "+str(path))
    meta=load(root/T/"manifest.json")
    protocol=check_protocol(root,meta)
    print("Verified protocol and IDs",flush=True)
    training=compare(root,meta)
    print("Verified C/E rows",flush=True)
    pins=identity(root,meta)
    summary={"status":"passed","implementation":"independent C/E audit from recorded messages and raw tokenizer",
             "protocol":protocol,"training":training,"verified_assets":pins,
             "tool_reexecution":False,"model_calls":0,"server_access":False,
             "training_manifest_sha256":sha(root/T/"manifest.json"),
             "pins":{str(p):h for p,h in HASHES.items()},"review_script_sha256":sha(Path(__file__))}
    with args.out.open('x',encoding='utf-8') as f:
        f.write(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(training,ensure_ascii=False))
if __name__=="__main__":
    main()
