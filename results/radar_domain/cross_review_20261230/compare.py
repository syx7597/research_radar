"""Aggregate two separately sealed AI reviews. Run from this directory or repository root."""
from collections import Counter
from pathlib import Path
from itertools import product
import sys, json, hashlib
from recount import ROOT, HERE, DATA, STUDY, PINS, PACK, verified, sha, get, rows, recount_views, check_packet, tally

sys.path.insert(0,str(ROOT))
from experiments.radar_domain.coverage_representation import decode_flat, decode_bound
D = DATA / 'radar_cross_20261230'
WHO = ('alpha','beta')


def idx(items,key,count):
    d = {x[key]:x for x in items}
    assert len(d)==len(items)==count
    return d


def load_sealed(w):
    root=D/w
    seal=get(root/'seal.json')
    assert w in (seal.get('reviewer') or seal.get('identity')).lower()
    pins=seal['sha256']
    assert verified(root/'own9.sha256').decode().split()[0]==pins['own9.json']
    result=[]
    for nm,key,n in [('own9.json','case',9),('ratings9.json','case',9),('answers24.json','id',24)]:
        result.append(idx(get(root/nm,pins[nm]),key,n))
    return result


def unpack_review(name,marker,idkey,n):
    html=verified(PACK/'radar_review'/name).decode()
    items=json.JSONDecoder().raw_decode(html.split(marker)[1])[0]
    return idx(items,idkey,n)


def paired_counts(pairs):
    # Every unresolved boolean is allowed both possibilities. These are ranges,
    # not binomial intervals. Preserve every item in the denominator.
    net_values=[]
    counts=Counter()
    for q,answers in pairs.items():
        state=tuple(answers[k] for k in ('flat','bound'))
        if 'uncertain' in state: counts['unresolved']+=1
        elif state[0]==state[1]: counts['tie']+=1
        elif state[1]=='correct':counts['bound_only']+=1
        else:counts['flat_only']+=1
        z=[(0,1) if v=='uncertain' else (int(v=='correct'),) for v in state]
        net_values.append([b-a for a,b in product(*z)])
    return {k:counts[k] for k in ('bound_only','flat_only','tie','unresolved')} | {
        'net_min':sum(map(min,net_values)),'net_max':sum(map(max,net_values))}


def field_audit():
    spec=get(STUDY/'coverage_v2/protocol.json')['inputs']
    material=rows(verified(ROOT/spec['path'],spec['sha256']))
    views={}
    for row in material:
        if row['question_id']=='RQ2-RNG-06' and row['arm'] in ('flat','bound'):
            arm=row['arm']
            payload=json.loads(row['messages'][-1]['content'])['evidence']
            decoded=(decode_flat if arm=='flat' else decode_bound)(json.dumps(payload,ensure_ascii=False))
            assert not row['truncated']
            views[arm]=[r for r in decoded if r['record_id']=='WX-0117']
    assert len(views['flat'])==1 and views['flat']==views['bound']
    saved=views['bound'][0]
    assert saved['attribute']=='required_diameter' and saved['value']['text']=='1.8m/6ft'
    weather=get(DATA/'radar_sources_v2/curation_v1/weather.v2.json')
    candidates=[v for v in weather['records'] if v['attribute']=='required_diameter' and v['component']=='radome']
    assert len(candidates)==3
    assert all('diamet' not in str(v['citation']['spans']).lower() for v in candidates)
    # Future annotation proposal, without changing the evaluated corpus.
    write(D/'field_notes.json',{'status':'suggested_future_annotation_only','frozen_inputs_changed':False,
        'field':'required_diameter','suggested_neutral_term':'required_radome_size',
        'review_records':[{'record_id':v['record_id'],'condition':v['conditions_all'],'size':v['value']['text'],
                           'locator':v['locator'],'source':v['citation']['chunk_id']} for v in candidates]})
    return dict(record_present_in_both_views=True,identical_record=True,attribute='required_diameter',
                reading='radome size explicitly stated, measurement axis not explicit in cited footnote',
                similar_records_to_check=len(candidates),changed_source_data=False)


def write(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')


def main():
    assert __debug__
    pack=check_packet()
    verified(HERE/'protocol.md')
    new={w:load_sealed(w) for w in WHO}
    m=get(PACK/'researcher/manifest.json')
    key=get(PACK/'researcher/private_unblind.json',m['researcher_files']['private_unblind.json'])
    refs=get(PACK/'researcher/references_after_review.json',m['researcher_files']['references_after_review.json'])
    assert key['packet']==pack['review9_packet'] and refs['human_gold'] is False
    ref=idx(refs['rows'],'question_id',24)
    blind=unpack_review('review9.html','const cards=','case',9)
    qs=unpack_review('sources24.html','questions=','id',24)
    semantic=get(D/'semantic_comparison24.json')['rows']
    mapping=idx(key['cases'],'case',9)
    assert set(ref)==set(qs)==set(semantic)
    per9, per24=[],[]
    trial,raw=recount_views()
    all_changed={i for i,r in raw.items() if r['flat']['body']!=r['bound']['body']}
    assert {r['question_id'] for r in mapping.values()}==all_changed
    overlap=all_changed & set(qs)
    assert len(overlap)==1
    for w,(own,evaluated,old) in new.items():
        assert set(own)==set(evaluated)==set(blind)==set(mapping)
        assert set(old)==set(ref)
        for i,z in own.items():
            assert z['question']==blind[i]['question'] and z['source'] in blind[i]['sources']
            assert all(z[k] for k in ('answer','location','evidence'))
        for i,z in old.items():
            assert z['question']==qs[i]['text'] and any(s['href'].split('#')[0]==z['source'] for s in qs[i]['sources'])
            assert all(z[k] for k in ('answer','location','evidence'))
        for i in overlap:
            c=next(k for k,v in mapping.items() if v['question_id']==i)
            assert own[c]['question']==old[i]['question'] and own[c]['answer']==old[i]['answer']
    for i,r in ref.items():
        labels=semantic[i]
        assert labels[0] in ('match','uncertain','conflict') and labels[1] in ('match','uncertain','conflict')
        assert labels[2] in ('ordered','direct') and labels[3].strip()
        per24.append(dict(id=i,question=qs[i]['text'],reference=r['reference']['answer_zh'],
                          interpretation=r['scoring_interpretation'], comparison=labels,
                          independent={w:new[w][2][i] for w in WHO}))
    ratings={w:{} for w in WHO}
    original={}
    for case,v in mapping.items():
        q=v['question_id']
        assert sha(blind[case]['question'].encode())==v['question_sha256']
        record={'case':case,'id':q,'question':blind[case]['question'],'arms':{},
                'own':{w:new[w][0][case] for w in WHO}}
        original[q]={}
        for side,entry in v['responses'].items():
            arm=entry['arm']
            assert sha(blind[case][side].encode())==entry['display_text_sha256']
            assert entry['answer_correct_original_ai']==raw[q][arm]['body']
            f=DATA/'radar_sources_v2/evaluation_v1'/arm/(q+'.json')
            saved=json.loads(verified(f,entry['output_file_sha256']))['generated_text']
            assert json.loads(saved)['answer_text']==blind[case][side]
            orig='correct' if raw[q][arm]['body'] else 'incorrect'
            original[q][arm]=orig
            record['arms'][arm]=dict(original=orig,text=blind[case][side])
            for w in WHO:
                z=new[w][1][case]
                assert z[side] in ('correct','incorrect','uncertain') and z[side+'_reason'].strip()
                ratings[w].setdefault(q,{})[arm]=z[side]
                record['arms'][arm][w]=dict(rating=z[side],reason=z[side+'_reason'])
        assert set(original[q])=={'flat','bound'}
        per9.append(record)
    all_items=[(i,k) for i in original for k in ['flat','bound']]
    same=sum(ratings['alpha'][i][k]==ratings['beta'][i][k] for i,k in all_items)
    consensus={i:{a:(ratings['alpha'][i][a] if ratings['alpha'][i][a]==ratings['beta'][i][a] else 'uncertain')
                  for a in ('flat','bound')} for i in original}
    def compare(z):
        result=paired_counts(z)
        result.update(confirm=sum(z[i][k]==original[i][k] for i,k in all_items),
                      opposite=sum(z[i][k]!=original[i][k] and z[i][k]!='uncertain' for i,k in all_items),
                      uncertain=sum(z[i][k]=='uncertain' for i,k in all_items))
        return result
    assert [(i,a) for i,a in all_items if consensus[i][a]=='uncertain']==[('RQ2-RNG-06','bound')]
    u='RQ2-RNG-06'
    assert all(raw[u]['bound'][k] and not raw[u]['flat'][k] for k in ('body','joint','resolved'))
    groups=get(STUDY/'coverage_v2/evaluation_policy.json')['question_groups']
    # One unresolved answer. A separate stress test accepts the numerical limit
    # in the average-power response, contrary to the original strict inequality rule.
    assert consensus['RQ2-GMW-05']=={'bound':'correct','flat':'incorrect'}
    base_other=tally(raw,set(raw)-all_changed,'body')
    assert base_other['questions']==87 and base_other['net']==0
    scenarios={}
    for kind in ['retain_original','withhold_uncertain_credit','also_accept_limit_without_strict_sign']:
        temp={i:{a:r.copy() for a,r in entries.items()} for i,entries in raw.items()}
        if kind!='retain_original':
            for k in ('body','joint','resolved'):temp[u]['bound'][k]=False
        if kind=='also_accept_limit_without_strict_sign':
            temp['RQ2-GMW-05']['flat']['body']=True
        scope=('body',) if kind=='also_accept_limit_without_strict_sign' else ('body','joint','resolved')
        scenarios[kind]={}
        for f in scope:
            vals=[tally(temp,{i for i in groups if groups[i]!=g},f)['net'] for g in set(groups.values())]
            scenarios[kind][f]=dict(tally(temp,set(groups),f),omit_one_source_net=[min(vals),max(vals)])
    write(D/'comparison_detail.json',{'reviews':per9,'fixed_sample':per24})
    summary={'date':'2026-12-30','method':'Two context-isolated AI agents, same model family. Independent original-answer records sealed before masked pair review. Lead semantic comparison performed after unblinding. No human observations.',
             'prior_history':'Post hoc review of all nine discordant answer-body pairs plus the existing stratified 24-question sample. One identical question reused, counted separately by task.',
             'packet':pack,'human_reviews_added':0,'new_model_training_or_inference_runs':0,
             'observed':{'answer_pairs':9,'masked_answers':18,'rating_agreement_including_uncertain':same,
                         'by_review':{w:compare(z) for w,z in ratings.items()},'both':compare(consensus)},
             'fixed_sample':{'questions':len(qs),'source_groups':len({groups[q] for q in qs}),
                         'reference_match':{w:dict(Counter(v[k] for v in semantic.values())) for k,w in enumerate(WHO)},
                         'both_match':sum(v[:2]==['match','match'] for v in semantic.values()),
                         'basis':dict(Counter(v[2] for v in semantic.values())),'question_overlap':len(overlap),
                         'overlap_first_answer_reused':True,'unique_questions_combined':len(set(qs)|all_changed)},
             'field_origin':field_audit(),'scenarios':scenarios,'other_87_answers_held_fixed':base_other,
             'limits':'Sensitivity scenarios keep all other original judgments fixed. Joint scores are arithmetic consequences of retaining or withholding answer credit. The new reviewers did not rate supplied evidence or citations. No new 96-item accuracy estimate, external transfer claim or independent human judgment.',
             'input_sha256':PINS,'code_sha256':sha(Path(__file__).read_bytes()),'recount_code_sha256':sha((HERE/'recount.py').read_bytes()),'private_comparison_sha256':sha((D/'comparison_detail.json').read_bytes())}
    write(HERE/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ['observed','fixed_sample','scenarios']},ensure_ascii=False))


if __name__=='__main__':
    main()
