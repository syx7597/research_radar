"""Additional cross-platform mismatch inventory and aggregate checks for a verified run."""
from pathlib import Path
from collections import Counter
import argparse
import json
import os
import sys

import supplement as s


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","review","run","analysis","out"):
        cli.add_argument("--"+arg,required=True,type=Path)
    cli.add_argument("--analyzer",type=Path,default=s.HERE.parent/"ace_full_analysis/analyze.py")
    args=cli.parse_args()
    src=args.analysis
    root=args.root.resolve(strict=True)
    outfile=args.out.resolve()
    s.require(not sys.flags.ignore_environment and __debug__ and os.getenv("PYTHONHASHSEED")=="20261003","Fixed execution seed required")
    s.require(not outfile.exists() and not outfile.is_relative_to(root) and
              not outfile.is_relative_to(args.run.resolve()),"Use a new external report file")
    full=s.module(args.analyzer,"_review",s.ANALYZER_PIN)
    verified,snapshot=s.gate(args.review,args.run,full)
    summary=s.load(src/"summary.json")
    s.require(summary["status"]=="verified" and summary["script_sha256"]==s.sha(s.__file__)
              and summary["protocol_sha256"]==s.PROTOCOL_PIN and summary["e_states_sha256"]==s.sha(src/"states_E.jsonl")
              and summary["review_sha256"]==s.sha(args.review) and summary["verified_run_sha256"]==snapshot.pins,
              "Unexpected source or primary result identity")
    for p,h in summary["old_inputs_sha256"].items():
        s.require(s.sha(root/p)==h,"Old identity changed")
    sys.path.insert(0,str(root))
    from experiments.recovery_ace import repair_dag as d
    ex=d.KoPLExecutor(root/d.KB,source_root=root/d.BASE)
    data=list(d.rows(src/"states_E.jsonl"))
    findings={}
    for arm in s.E:
        rows=[x for x in data if x["group"]==arm]
        subject=summary["groups"][arm]
        # Restore integer histogram keys from the JSON object representation.
        for block in subject["offsets"].values():
            for level in ("strict","detail_sensitivity"):
                for method in s.METHODS[:-1]:
                    cmp=block[level].get(method+"_vs_dag",{})
                    if "histogram" in cmp:
                        cmp["histogram"]={int(k):v for k,v in cmp["histogram"].items()}
        s.check_stats(rows,subject)
        bad={x["qid"]:x["replay_notes"]["event"] for x in rows if x["t"]==0 and x["replay"]=="different"}
        details=Counter(k for x in rows if x["t"]==0 and x["replay"]=="detail" for k in x["replay_notes"])
        records={}
        for i in (0,1):
            for item in snapshot.lines(f"predictions/{arm}_part{i}.jsonl"):
                q=d.key(item["id"])[:18]
                if q not in bad:
                    continue
                ep=d.Episode(ex)
                for j,old in enumerate(item["events"]):
                    new=d.execute_response(ep,item["messages"][2+2*j]["content"])
                    if d.match_event(old,ep.events[-1])!="different":
                        continue
                    s.require(j==bad[q],"Different first mismatch")
                    prev=old["observation"]
                    records[q]={"zero_based_event_index":j,"tool":old["tool"],
                                "operation":old["arguments"].get("function","invalid"),
                                "original_success":prev["ok"],"local_success":new["ok"],
                                "changed_observation_fields":sorted(k for k in set(prev)|set(new)
                                     if prev.get(k)!=new.get(k))}
                    break
        s.require(records.keys()==bad.keys(),"Dropped mismatch")
        findings[arm]={"first_different_events":records,"detail_only_question_types":dict(details),
                       "all_offsets_checked":list(s.OFFSETS)}
    for arm in s.AC+s.E:
        main=summary["groups"][arm]["offsets"]["4"]
        combined=main["strict"]
        binary=main["strict_strata"]["multi_input"]
        other=main["strict_strata"]["unary_or_nullary"]
        s.require(combined["eligible"]==binary["eligible"]+other["eligible"],"Stratum mismatch")
        for method in s.METHODS:
            for metric in ("total","fits"):
                s.require(combined["arms"][method][metric]==binary["arms"][method][metric]+other["arms"][method][metric],"Check counts")
    snapshot.recheck()
    result={"status":"verified","review":"additional_mismatch_inventory_only","worker_count":1,
            "script_sha256":s.sha(__file__),"primary_summary_sha256":s.sha(src/"summary.json"),
            "states_sha256":summary["e_states_sha256"],"local_replay":findings,
            "server_replay_rows":verified["producer_reported_replay_rows"],
            "runtime_difference_cause":"not inferred; input files unchanged; no reclassification or score changes"}
    with outfile.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2); f.write("\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
