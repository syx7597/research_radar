"""Recount immutable stored judgments; no language model calls or human scores."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import hashlib
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data"
STUDY = ROOT / "results/radar_domain"
PACK = DATA / "radar_human_review_20261229"
SEM = DATA / "radar_sources_v2/semantic_review_v1"
PINS = {}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def verified(path, digest=None):
    b = path.read_bytes()
    h = sha(b)
    if digest is not None and h != digest:
        raise ValueError(path.name)
    PINS[str(path.relative_to(ROOT))] = h
    return b


def get(path, digest=None):
    return json.loads(verified(path, digest))


def rows(path):
    return [json.loads(k) for k in path.splitlines()]


def check_packet():
    m = get(PACK / "researcher/manifest.json")
    verified(PACK / "radar_review.zip", m["reviewer_zip_sha256"])
    with zipfile.ZipFile(PACK / "radar_review.zip") as z:
        assert set(z.namelist()) == {"radar_review/"+name for name in m["reviewer_files"]}
        for name, h in m["reviewer_files"].items():
            assert sha(z.read("radar_review/"+name)) == h
            verified(PACK / "radar_review" / name, h)
    assert m["questions"] == [9, 24] and m["overlap"] == 1
    return {k:m[k] for k in ("files","source_files","questions","overlap","review9_packet","sources24_packet","reviewer_zip_sha256")}


def joint(r):
    return r["answer_correct"] and r["supported_by_supplied_evidence"] and r["citations_support"]


def tally(data, ids, field):
    counts = Counter((data[i]["flat"][field], data[i]["bound"][field]) for i in ids)
    win, loss = counts[False, True], counts[True, False]
    return dict(questions=len(ids), raw=sum(data[i]["raw"][field] for i in ids),
                flat=sum(data[i]["flat"][field] for i in ids),
                bound=sum(data[i]["bound"][field] for i in ids),
                both=counts[True,True], neither=counts[False,False],
                bound_only=win, flat_only=loss, net=win-loss)


def recount_views():
    original = get(STUDY / "coverage_v2/semantic_summary.json")
    alt = get(STUDY / "coverage_v2_citation_sensitivity_v1/semantic_summary.json")
    policy = get(STUDY / "coverage_v2/evaluation_policy.json", original["policy_sha256"])
    manifest = get(SEM / "manifest.json")
    mapping = get(SEM / "mapping_for_adjudicator_only.json", manifest["mapping_sha256"])
    before = get(SEM / "final_verdicts.json", original["private_verdicts_sha256"])
    after = get(ROOT / alt["private_verdicts"]["path"], alt["private_verdicts"]["sha256"])
    ds = [{r["review_id"]:r for r in d["rows"]} for d in (mapping, before, after)]
    assert set(ds[0])==set(ds[1])==set(ds[2]) and len(ds[0])==288
    assert all(len(d["rows"])==288 for d in [mapping,before,after])
    opt = defaultdict(dict)
    output_digests = []
    for token, m in ds[0].items():
        x,y = ds[1][token],ds[2][token]
        i, a = m["question_id"],m["arm"]
        assert i==x["question_id"]==y["question_id"] and a not in opt[i]
        out = DATA / "radar_sources_v2/evaluation_v1" / a / (i+".json")
        assert sha(out.read_bytes())==m["output_sha256"]
        output_digests.append(m["output_sha256"])
        assert all(x[f]==y[f] and type(x[f]) is bool for f in ["answer_correct","supported_by_supplied_evidence","binding_error_any"])
        assert all(type(z["citations_support"]) is bool for z in (x,y))
        opt[i][a]=dict(body=x["answer_correct"],joint=joint(x),resolved=joint(y),binding_error=x["binding_error_any"])
    groups=policy["question_groups"]
    assert set(groups)==set(opt) and len(opt)==96
    assert all(set(j)=={"raw","flat","bound"} for j in opt.values())
    measures=("body","joint","resolved","binding_error")
    def tab(ids):
        return {m:tally(opt,ids,m) for m in measures}
    totals = tab(set(opt))
    for a in ("raw","flat","bound"):
        b=original["adjudicated"]["overall"][a]
        assert [totals[k][a] for k in measures]==[b["answer_correct"],b["joint_correct"],alt["uniform_resolver"]["overall"][a]["joint_correct"],b["binding_error_any"]]
    by_group={}
    for g in sorted(set(groups.values())):
        sub={i for i in groups if groups[i]==g}
        assert len(sub)==12
        by_group[g]={"subset":tab(sub),"omit":tab(set(opt)-sub)}
    assert len(by_group)==8
    omit={}
    for k in measures:
        v=[x["omit"][k]["net"] for x in by_group.values()]
        omit[k]=[min(v),max(v)]
    return dict(overall=totals, by_source=by_group, leave_one_source_out_net_range=omit,
                stored_outputs_verified=len(output_digests), ordered_output_set_sha256=sha("".join(sorted(output_digests)).encode())),opt


def recount_execution():
    stored={}
    for tag in ["I_dev_attempt_20261205_v2","catalog_dev_20261205_v1","schema_dev_20261205_v1","discovery_tail_20261208_v1","mechanism_20261209_v1"]:
        meta=get(STUDY / tag / ("score_predicate_guard_v1.json" if tag.startswith("I_dev") else "score.json"))
        pin=meta["private_scored_rows"]
        rr=rows(verified(ROOT/pin["path"],pin["sha256"]))
        if tag.startswith("mechanism"):
            assert len(rr)==len(set((x['arm'],x['id'],x['condition']) for x in rr))==168
            assert len(set(x["id"] for x in rr))==21
            assert set((x['arm'],x['condition']) for x in rr)=={(a,c) for a in meta['by_arm'] for c in ['clean','divergent']}
            for a in meta['by_arm']:
                for c in ('clean','divergent'):
                    pool=[x for x in rr if (x['arm'],x['condition'])==(a,c)]
                    assert len(pool)==21 and all(sum(x[k] for x in pool)==meta['by_arm'][a][c][k] for k in ['completed','supported_correct','scalar_correct'])
            stored[tag]={c:{k:sum(x[k] for x in rr if x["condition"]==c) for k in ["completed","scalar_correct","supported_correct"]} for c in ["clean","divergent"]}
        else:
            assert len(rr)==len({x["id"] for x in rr})==108
            verified_counts={}
            for p,n in [("real_development",12),("synthetic_development",96)]:
                pool=[x for x in rr if x["population"]==p]
                assert len(pool)==n
                verified_counts[p]={k:sum(x[k] for x in pool) for k in ["correct","completed"]}
                assert all(meta['by_population'][p][k]==v for k,v in verified_counts[p].items())
            stored[tag]=verified_counts
    return stored


if __name__ == "__main__":
    assert __debug__, "Run without optimization"
    verified(HERE/'protocol.md')
    packet=check_packet()
    summary, _=recount_views()
    execution=recount_execution()
    result=dict(scope="Recount stored scores and verify archived identities. Prior model outputs and judgments preserved.",
                review_date="2026-12-30", packet=packet, views=summary, task_scores=execution,
                sha256=PINS, code_sha256=sha(Path(__file__).read_bytes()), human_reviews_added=0)
    (HERE/"recount.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(summary["overall"], summary["leave_one_source_out_net_range"], execution)
