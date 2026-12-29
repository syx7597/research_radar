"""Offline tests with synthetic traces and a public aggregate correctness histogram."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import analyze as a


def dump(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x)+"\n")


def fake_run(path):
    runs={}
    gpu={t:i for i,t in enumerate(a.layout())}
    for tag,(arm,offset,length) in a.layout().items():
        prefix="predictions/"+tag
        dump(path/(prefix+".jsonl"),{"test":True})
        runs[tag]=dict(command="generate",batch_size=8,offset=offset,limit=length,
              seed=a.SEED,max_context=8192,max_generated=2048,program=False,questions=a.QUESTIONS,
              model="models/qwen2.5-3b-instruct",kb="datasets/kqa_pro/kb.json",
              adapter="data/ace_20261212_v1/"+arm+"/model",output=a.OUT_PREFIX+prefix+".jsonl")
        dump(path/(prefix+".runtime.json"),dict(status="completed",selected_questions=length,
              source_questions=a.N,seconds=22.1,config=runs[tag]))
    dump(path/"protocol.json",dict(version="supplement_E_full_v1",weights=a.WEIGHTS,
         at=1000,source_sha256=a.SCRIPT_SHA,answer_sha256_deferred=a.PINS[a.GOLD],cap_hours=a.MAX_H,
         prior_ACE_hours=a.PRIOR,prior_project_hours=a.START,runs=runs,gpu_by_tag=gpu,
         inputs_sha256={k:a.PINS[k] for k in (a.QUESTIONS,a.OLD+"protocol.json",a.SUMMARY)}))
    sha=a.digest(path/"protocol.json")
    dump(path/"launch.json",dict(protocol_sha256=sha,pid=99,command=a.COMMAND+["run"],initiated=1001))
    dump(path/"replayed.json",dict(rows=2*a.N,mismatches=0,gold_opened=False,at=1200))
    for tag in a.layout():
        prefix="predictions/"+tag
        dump(path/a.job_name(tag),dict(name=a.JOB_PREFIX+tag,protocol_sha256=sha,user="yxsong",gpus=[gpu[tag]],
             supervisor_pid=99,command=a.COMMAND+["child",tag],status="completed",
             started_at=1002,heartbeat_at=1102,finished_at=1102,gpu_seconds=100.,child_pid=100+gpu[tag],
             returncode=0,runtime_sha256=a.digest(path/(prefix+".runtime.json")),
             predictions_sha256=a.digest(path/(prefix+".jsonl"))))
    dump(path/"score.json",{"answers_opened_after_replay":True,"correct":dict.fromkeys(a.NEW_ARMS,1),
                             "questions_per_model":a.N})
    h=400./3600
    complete={"status":"completed","protocol_sha256":sha,"budget":{"active":0,"combined_hours":a.PRIOR+h,
              "extra_hours":h,"project_hours":a.START+h,"seconds_left":(a.MAX_H-h)*3600},
              "replay_rows":2*a.N,"replay_mismatches":0,"outputs_sha256":{
               p.relative_to(path).as_posix():a.digest(p) for p in path.rglob("*")
               if p.is_file() and p.name!="protocol.json"}}
    dump(path/"complete.json",complete)
    return complete


class Terminal(TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path=Path(d.name)
        self.tree=a.Tree(self.path)
        self.complete=fake_run(self.path)
        pin=patch.object(a,"PROTOCOL_SHA",self.complete["protocol_sha256"])
        pin.start()
        self.addCleanup(pin.stop)

    def change(self,name,**values):
        p=self.path/name
        obj=json.loads(p.read_text())
        dump(p,{**obj,**values})
        self.complete["outputs_sha256"][name]=a.digest(p)
        dump(self.path/"complete.json",self.complete)

    def test_failed_job_even_with_rehashed_receipt(self):
        self.change(a.job_name(next(iter(a.layout()))),status="failed")
        with self.assertRaises(a.Invalid):
            a.verify_terminal(self.tree)

    def test_budget_tampered(self):
        self.complete["budget"]["seconds_left"]+=1200
        dump(self.path/"complete.json",self.complete)
        with self.assertRaises(a.Invalid):
            a.verify_terminal(self.tree)

    def test_unreplayed_status(self):
        self.change("replayed.json",gold_opened=True)
        with self.assertRaises(a.Invalid):
            a.verify_terminal(self.tree)

    def test_wrong_launcher(self):
        self.change("launch.json",pid=1)
        with self.assertRaises(a.Invalid):
            a.verify_terminal(self.tree)

    def test_wrong_worker_cost(self):
        self.change(a.job_name(next(iter(a.layout()))),gpu_seconds=99.0)
        with self.assertRaises(a.Invalid):
            a.verify_terminal(self.tree)

    def test_resealed_wrong_gpu(self):
        self.change(a.job_name(next(iter(a.layout()))),gpus=[5])
        with self.assertRaises(a.Invalid):
            a.verify_terminal(self.tree)

    def test_receipt_and_runtime(self):
        a.verify_terminal(self.tree)
        for tag,(arm,start,n) in a.layout().items():
            a.metadata(self.tree,"predictions/",tag,arm,start,n)
        self.tree.recheck()

    def test_no_rows_before_completion(self):
        for key,value in [("status","running"),("replay_mismatches",1),("replay_rows",3999)]:
            dump(self.path/"complete.json",{**self.complete,key:value})
            with self.subTest(field=key),patch.object(a.Tree,"lines",side_effect=AssertionError("Read a row")),self.assertRaises(a.Invalid):
                a.inputs(None,a.Tree(self.path))

    def test_malformed_receipts(self):
        refs=self.complete["outputs_sha256"]
        for x in [{**self.complete,"protocol_sha256":"0"*64},
                  {**self.complete,"outputs_sha256":{k:v for k,v in refs.items() if "part1" not in k}},
                  {**self.complete,"outputs_sha256":{k:v for k,v in refs.items() if not k.startswith("jobs/")}}]:
            dump(self.path/"complete.json",x)
            with self.assertRaises(a.Invalid):
                a.verify_terminal(a.Tree(self.path))

    def test_modified_part(self):
        dump(next(self.path.glob("predictions/*.jsonl")),{"other":1})
        with self.assertRaises(a.Invalid):
            a.verify_terminal(self.tree)

    def test_inappropriate_replay_attestation(self):
        score=self.path/"score.json"
        dump(score,dict(correct=dict.fromkeys(a.NEW_ARMS,1),answers_opened_after_replay=False))
        self.complete["outputs_sha256"]["score.json"]=a.digest(score)
        dump(self.path/"complete.json",self.complete)
        with self.assertRaises(a.Invalid):
            a.verify_terminal(self.tree)

    def test_extraneous_part(self):
        dump(self.path/"predictions/unplanned.jsonl",{})
        with self.assertRaises(a.Invalid):
            a.verify_terminal(self.tree)

    def test_wrong_seed_or_offset(self):
        a.verify_terminal(self.tree)
        for arm,start in [(a.NEW_ARMS[0],a.HALF),(a.NEW_ARMS[1],0)]:
            with self.assertRaises(a.Invalid):
                a.metadata(self.tree,"predictions/",a.NEW_ARMS[0]+"_part0",arm,start,a.HALF)

    def test_path_must_not_escape(self):
        for path in ("../a","/absolute","a//bad","a/./skip","a/../b","link"):
            if path=="link":(self.path/path).symlink_to(self.path/"complete.json")
            with self.subTest(path=path),self.assertRaises(a.Invalid):
                self.tree.pin(path)


class Statistics(TestCase):
    def test_original_compare(self):
        for gold,pred,yes in [("1","1.0",1),("10 metres","10.000001 metres",1),
                 ("10 metres","10 feet",0),("2020-09-02","2020",1),("2020","2020-09-23",1),
                 ("2020-09-02","2020-10-02",0),("None",None,0),("None","None",1),
                 ("Paris","paris",0),("-12.7","-12",1),("0","",0)]:
            self.assertEqual(a.score(gold,pred),yes)

    def test_transition_net_and_sign(self):
        base=[dict(state=s) for s in ("unfinished","correct","correct","finished_wrong","finished_wrong")]
        high=[dict(state=s) for s in ("correct","unfinished","correct","finished_wrong","correct")]
        change,delta=a.compare_seed(base,high,with_ci=False)
        self.assertEqual(delta,[1,-1,0,0,1])
        self.assertEqual((change["completion_boundary_net"],change["both_finished_net"]),(0,1))
        self.assertEqual((change["corrected"],change["regressed"],change["net_corrected"]),(2,1,1))

    def test_opposite_seed_effects_cancel_within_each_question(self):
        arms={"A_20261003":[{"state":"correct"}],"C_20261003":[{"state":"unfinished"}],
              "A_20261004":[{"state":"unfinished"}],"C_20261004":[{"state":"correct"}]}
        with patch.object(a,"REPS",50):
            x=a.contrast(arms,"C-A")
        self.assertEqual(x["ci95_pp"],[0.,0.])
        self.assertEqual(x["delta_pp"],0)
        self.assertEqual(x["per_seed"]["20261003"]["delta_pp"],-100)

    def test_known_aggregate_control(self):
        # Counts only. Each cell is A1,C1,A2,C2. No individual ID, response or E value.
        counts={"1111":1398,"0000":184,"0101":76,"0111":63,"1101":42,"0001":37,
                "1011":34,"0100":30,"1010":25,"1110":21,"0010":19,"0011":19,
                "1100":18,"0110":16,"1000":11,"1001":7}
        traces={arm:[dict(state="correct" if bits[i]=="1" else "finished_wrong")
                     for bits,n in counts.items() for _ in range(n)] for i,arm in enumerate(a.OLD_ARMS)}
        stats=a.contrast(traces,"C-A")
        self.assertEqual(stats["questions"],2000)
        self.assertEqual(stats["delta_pp"],4.725)
        self.assertEqual(stats["ci95_pp"],[3.474375,5.975])
        self.assertEqual(stats["per_seed"]["20261003"]["ci95_pp"],[3.85,6.95])
        self.assertEqual(stats["per_seed"]["20261004"]["ci95_pp"],[2.54875,5.6])

    def test_empty_and_unmatched(self):
        for gaps in ([],[2],[-1,.5]):
            with self.assertRaises(a.Invalid):
                a.bootstrap_pp(gaps,joint=False)
        with self.assertRaises(a.Invalid):
            a.compare_seed([{"state":"correct"}],[])

    def test_row_validation(self):
        q=dict(id="fixture",question="Q")
        obs={"ok":True,"done":True,"answer":"x"}
        r=dict(id=q["id"],events=[{"tool":"finish","arguments":{"answer_handle":0},"observation":obs}],
               messages=[dict(role="system",content="sys"),dict(role="user",content="Q"),
                         dict(role="assistant",content=""),dict(role="tool",content=json.dumps(obs))],
               prediction="x",selected_handle=0,stop_reason="finished",calls=1,invalid_calls=0,
               input_tokens=5,generated_tokens=7,total_tokens=12)
        with patch.object(a,"SYSTEM",a.hashlib.sha256(b"sys").hexdigest()):
            self.assertEqual(a.trace(r,q)["prediction"],"x")
            for key,value in [("total_tokens",11),("id","bad"),("stop_reason","context_budget"),
                              ("selected_handle",3),("invalid_calls",1)]:
                with self.subTest(key=key),self.assertRaises(a.Invalid):
                    a.trace({**r,key:value},q)

    def test_export_is_aggregate_only(self):
        traces={arm:[dict(state="correct",stop_reason="finished",calls=2,invalid_calls=0,
                          input_tokens=90,generated_tokens=10,total_tokens=100)] for arm in a.ARMS}
        with patch.object(a,"REPS",20):
            metrics={arm:a.metrics(rows) for arm,rows in traces.items()}
            comp={p:a.contrast(traces,p) for p in a.PAIRS}
        payload={"arms":metrics,"contrasts":comp,
                 "exploratory_paired_skeleton":{s:dict(questions=1,contrasts=comp) for s in ("seen","unseen")}}
        with TemporaryDirectory() as d:
            f=Path(d)/"new"
            a.export(payload,f)
            self.assertEqual({p.name for p in f.iterdir()},{"REPORT.md","summary.json","metrics.csv","transitions.csv"})
            self.assertNotIn("prediction",json.loads((f/"summary.json").read_text())["arms"])
            with self.assertRaises(FileExistsError):
                a.export(payload,f)


if __name__=="__main__":
    main()
