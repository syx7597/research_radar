"""Verify bilingual A/C/E tables using only named aggregate summaries.
python3 -I -B src/verify_aggregate.py <project-root> <generalization/report.md>
"""
from pathlib import Path
import hashlib, json, math, re, sys
ROOT=Path(__file__).resolve().parent.parent
experiment=Path(sys.argv[1]).resolve()/"results/agent_feedback/ace_20261212_v1"
gpath=Path(sys.argv[2])
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def require(t,what):
    if not t: raise ValueError(what)
sp=experiment/"exports/summary.json"
rp=experiment/"independent_final_review.json"
mp=experiment/"exports/REPORT.md"
require(sha(sp)=="d000ed47fd74549ca0de323ca6ea2ed852d2fe6b510feb66013860b68e420956","wrong summary")
require(sha(rp)=="7f884f4b4164026d280570074f0d59c832083ec7c4fe1010782f8645d0bcb8ad","wrong review")
s=json.loads(sp.read_bytes())
r=json.loads(rp.read_bytes())
require(r['status']=="verified" and r['schema']=="ace_independent_recount_resume_01_v1","unverified recount")
require(s["trace"]["review_sha256"]==sha(rp) and sha(rp) in mp.read_text(),"wrong report chain")
require(s['trace']['postflight_resumed_sha256']==r['reviewer_script_sha256'],"wrong independent reviewer")
for k in ("arm_totals","contrasts","primary","decision","eligible_pairs","selected_pairs","retained_continuations"):
    require(r[k]==s[k],k)
require(s['decision']=="C_over_E_on_D" and s['primary']=="C-E.divergent","wrong direction")
require(s["selected_pairs"]==280 and s["retained_continuations"]==3360 and s["executable_D"]==272,"cohort")
require(s["counts"]==dict(accepted=280,free_run_answer_correct=1566,no_shared_successful_prefix=153,divergence_terminated_episode=1),"selection")
g=gpath.read_text()
for key in ("5.952 [3.452, 8.452]","4.405 [2.024, 6.905]","420","47"):
    require(key in g,"coverage summary")
seeds=(20261003,20261004)
def rows(t):
    return [l.rstrip().removesuffix(r"\\").strip() for l in t.splitlines() if " & " in l]
lines=[]
cases=s["arm_totals"]
for arm in "ACE":
    for i,seed in enumerate(seeds,1):
        cell=cases[f"{arm}_{seed}"]
        n,d=cell["clean"],cell["divergent"]
        require(d['executable_D']==272 and d['rows']==n['rows']==280,"per-cell coverage")
        line=[n["correct"],d["correct"],d["finished"],d["invalid_calls"],d["total_tokens"],d["correct_reuse"]]
        lines.append("$"+f"{arm}_{i}$ & "+" & ".join(f"{v:,}" for v in line))
for key in ("C-E","C-A","E-A"):
    z=s["contrasts"][key]
    vals=["$"+key+"$"]
    for condition in ("divergent","clean","D_minus_N"):
        x=z[condition]
        lo,hi=x['ci95_pp']
        vals.append("$"+f"{x['delta_pp']:.2f}\\ [{lo:.2f},{hi:.2f}]$")
    lines.append(" & ".join(vals))
terms=["5.952","4.405","3.452,8.452","2.024,6.905","788,534","9,674,986","9,520,876",
       "4.725","20.59","33.72","3,360","30.00","10.00","20.00","24.64,35.36","14.82,25.18"]
for arm,expected in zip("ACE",(2,180,17)):
    require(sum(cases[f"{arm}_{i}"]["divergent"]["correct_reuse"] for i in seeds)==expected,"reuse")
    for cond in ("clean","divergent"):
        cells=[cases[f"{arm}_{i}"][cond] for i in seeds]
        terms.append(f"{100*sum(j['correct'] for j in cells)/560:.2f}")
        if arm!="A":
            terms.append(f"{sum(j['total_tokens'] for j in cells):,}")
for i in seeds:
    e=r["contrasts"]["C-E"]["divergent"]["seeds"][str(i)]
    terms.append(f"{e['delta_pp']:.2f}")
    require(e['wins']+e['ties']+e['losses']==280,"paired totals")
    require(e['losses']==10 and e['wins']==(93 if i==seeds[0] else 95),"win/loss")
usage=s["gpu_allocation_seconds"]
require(math.isclose(usage["round"],r["gpu_seconds"]),"cost")
terms.extend(f"{sec/3600:.2f}" for sec in (sum(usage["training"].values()),sum(usage["resumption"].values()),usage["round"]))
import csv
full=experiment.parent/"efull_20261213_v1"
supplement={full/"summary.json":"e8738cbb7d323eb26c60a72fa9f8ba600569695dc6a815efefd0542c64b6076a",
            full/"REPORT.md":"2ae12adc3022aa6b4ec0ae7d72366a5037c4a30983fb1f11d2e021529a805fbb",
            full/"metrics.csv":"ed374e6417c866a180c466a67b89c6ede587ba6ba48b6a297e75dc2e14fe170c",
            full/"transitions.csv":"bb83b7a0f967c0d9543238a0ceb0d497b986aae4d28760818159649924a33219",
            experiment/"behavior_280/REPORT.md":"aeb935c37a7037d48b53b348792ad376d27786d426bfaa94ce61674db6bc8164",
            experiment/"sensitivity_280/REPORT.md":"60ef3b74a1efa6af98fd0e718d6ae5dcf80bf6ae03237ad412890a1abc9c9935"}
require(all(sha(path)==value for path,value in supplement.items()),"supplement hashes")
f=json.loads((full/"summary.json").read_bytes())
require(f["status"]=="verified" and f["questions"]==2000 and f["producer_reported_replay_rows"]==4000 and
        f["independent_scoring"] and f['bootstrap']['seed']==20261003 and f['bootstrap']['replicates']==5000,"E verification")
def readcsv(fn):
    with (full/fn).open(encoding="utf-8-sig",newline="") as h:
        return list(csv.DictReader(h))
metrics=readcsv("metrics.csv")
require(len(metrics)==6 and {x["arm"] for x in metrics}==set(f["arms"]),"arm list")
for row in metrics:
    sub=f['arms'][row['arm']]
    for k in ('correct','finished','questions','failed_to_finish'):
        require(int(row[k])==sub[k],k)
    for k in sub['totals']:
        require(int(row[k])==sub['totals'][k],k)
for arm in "AEC":
    pair=[f['arms'][f"{arm}_{i}"] for i in seeds]
    cols=[arm]+[f"{x['correct']:,}" for x in pair]
    cols+=[f"{sum(x[field] for x in pair)/40:.3f}" for field in ("correct","finished")]
    cols+=[f"{sum(x['totals'][field] for x in pair)/4000:,.2f}" for field in ('invalid_calls','total_tokens')]
    lines.append(' & '.join(cols))
ts=readcsv("transitions.csv")
require(len(ts)==54,"transition grid")
for key in ("C-E","E-A","C-A"):
    pair=f['contrasts'][key]
    for seed in map(str,seeds):
        rows_csv={(x["baseline_state"],x["candidate_state"]):int(x["questions"]) for x in ts if x["seed"]==seed and x["contrast"]==key}
        sub=pair['per_seed'][seed]
        require(len(rows_csv)==9 and sum(rows_csv.values())==2000,"transition coverage")
        require(all(sub['row_baseline_to_column_candidate'][a][b]==count for (a,b),count in rows_csv.items()),"transition cells")
        submit=rows_csv['finished_wrong','correct']-rows_csv['correct','finished_wrong']
        non=rows_csv['unfinished','correct']-rows_csv['correct','unfinished']
        require(sub['both_finished_net']==submit and sub['completion_boundary_net']==non and sub['net_corrected']==submit+non,
                "state decomposition")
    if key!='C-A':
        for v in (pair['delta_pp'],*pair['ci95_pp'],*[pair['per_seed'][str(i)]['delta_pp'] for i in seeds]):
            terms.append(f"{v:.3f}")
        for field in ('net_corrected','completion_boundary_net','both_finished_net'):
            val=sum(pair['per_seed'][str(i)][field] for i in seeds)/2
            require(pair['mean_net_counts'][field]==val,"average transition counts")
require(f['contrasts']['C-E']['mean_net_counts']['net_corrected']==83,"net gain")
u=f['exploratory_paired_skeleton']['unseen']
require(u['questions']==420,'unseen skeleton subset')
terms.extend(f'{v:.3f}' for v in [u['contrasts']['C-E']['delta_pp'],*u['contrasts']['C-E']['ci95_pp']])
terms.extend(['34.5','48.5','21.5',f"{f['budget']['extra_hours']:.2f}"])
require(math.isclose(sum(f["gpu_seconds_per_shard"].values())/3600,f["budget"]["extra_hours"]),"extra hours")
def markdown_rows(p):
    return [[s.strip() for s in row.strip('|').split('|')] for row in p.read_text().splitlines() if row.startswith('|')]
beh=markdown_rows(experiment/"behavior_280/REPORT.md")
subset=markdown_rows(experiment/"sensitivity_280/REPORT.md")
net=[list(map(int,row[2:])) for row in beh if row[0]=='E 到 C']
require(len(net)==2 and [sum(a)/2 for a in zip(*net)]==[30,2,28,64,8,56,84],"matched-history decomposition")
require(any(row[1:]==['2/544','154/544','2/544'] for row in beh),"strict reference expressions")
require(any(row[1:]==['1','97','21'] for row in beh) and any(row[1:]==['18','18','15'] for row in beh),"counterexamples")
require(any(row[1:]==['106','33.02%','12.26%','+20.75 [12.74, 28.77]','30 / 7','26 / 5','11 / 1'] for row in subset),"nonempty sensitivity")
terms.extend(['154/544','2/544','33.02','12.26','20.75','12.74,28.77'])

for lang in ("zh","en"):
    body=(ROOT/"src"/f"manuscript_{lang}.tex").read_text()
    md=(ROOT/f"manuscript_{lang}.md").read_text()
    for line in lines:
        require(line in rows(body),lang+" table row "+line)
    for term in terms:
        require(term in body and term in md,lang+" missing "+term)
    require(len(re.findall(r'^\\\[\d+\\\]',md,re.M))==14,lang+" reference count")
    require(len(re.findall(r'^\*(?:Table |表)\d+',md,re.M))==9,lang+" table count")
    require(f"](assets/method_{lang}.png)" in md and (ROOT/"assets"/f"method_{lang}.png").exists(),"diagram")
    require(not any(x in md for x in ['??','{.csl',':::','{#']),"unresolved Markdown")
    require((ROOT/f"recovery_supervision_{lang}.pdf").read_bytes().startswith(b"%PDF-"),"PDF")
print(json.dumps({"status":"verified","covers":"A/C/E aggregate tables and selected bilingual numerical statements",
"review_sha256":sha(rp),"summary_sha256":sha(sp),"report_sha256":sha(mp),"coverage_report_sha256":sha(gpath),
"languages":["zh","en"],"matched_table_rows_per_language":len(lines),"matched_keys_per_language":len(set(terms)),
"supplement_sha256":{str(p.relative_to(experiment.parent)):v for p,v in supplement.items()},
"csv_metrics_rows_checked":len(metrics),"transition_cells_checked":len(ts),"source":"aggregates only","new_model_calls":0,"row_level_data_read":False},indent=2))
