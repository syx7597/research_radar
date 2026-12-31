"""Render a one-page research brief with vector plots, using macOS Chinese fonts."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
import json
base = Path(__file__).resolve().parent
root = base.parents[2]
read = lambda f: json.loads((root/f).read_text())
full = read('results/agent_feedback/efull_20261213_v1/summary.json')
strict = read('reports/thesis_review_20261229/public/audit.json')
dag = read('reports/thesis_review_20261229/dag/aggregate.json')['results']
reuse = read('results/agent_feedback/dag_training_20261230/accepted.json')
groups = reuse['results']['G_vs_L']['groups']
paths2 = read('results/agent_feedback/dag_training_20261230/behavior.json')['groups']
assert reuse['meets_controlled_reuse_criterion']
assert groups['reverse']['metrics']['primary']['first_minus_second']['delta_pp']==72.265625
assert paths2['reverse']['both_correct']['calls']=={'G':701,'L':864}
assert [paths2['reverse']['totals'][arm]['continuation_calls'] for arm in ('L','G')]==[1105,949]
assert [paths2['natural']['totals'][arm]['any_prefix_recomputed'] for arm in ('L','G')]==[427,349]
audit=read('results/radar_domain/cross_review_20261230/summary.json')
paths=read('results/agent_feedback/free_path_review_20261230/summary.json')
assert [paths['nested_event_by_question'][g]['distinct_questions'] for g in 'AEC']==[1,6,113]
assert audit['fixed_sample']['both_match']==24 and audit['observed']['both']['confirm']==17
assert audit['scenarios']['withhold_uncertain_credit']['body']['net']==6
assert full['contrasts']['C-A']['delta_pp'] == 4.725
assert round(strict['posthoc_contrasts']['s280_divergent_C-E_exact_and_answer']['delta_pp'], 2) == 26.96
assert [dag['all'][k] for k in ('ordered_prefix_calls', 'lcs_calls', 'dag_calls')] == [2017,1803,1762]
for name,file,index in [('Hei','STHeiti Medium.ttc',1),('Song','Supplemental/Songti.ttc',6),('SongBold','Supplemental/Songti.ttc',1)]:
    fm.registerFont(TTFont(name,'/System/Library/Fonts/'+file,subfontIndex=index))
c=Canvas(str(base/'研究成果一页摘要.pdf'),pagesize=A4,invariant=1)
c.setAuthor('')
c.setTitle('基于执行反馈的知识图谱问答方法研究 | 研究成果摘要')
W,H=A4
L,R=40,W-40
navy='#123249'
teal='#00695F'
body='#1C3441'
muted='#455F6D'
hair='#C5D2D5'
def text(x,top,t,size=11,face='Song',color=body,align='left'):
    c.setFillColor(colors.HexColor(color))
    c.setFont(face,size)
    w=fm.stringWidth(t,face,size)
    left=x if align=='left' else x-w
    assert left>=L-0.2 and left+w<=R+.2,(t,w)
    c.drawString(left,H-top,t)
def rule(top,x=L,stop=R,stroke=hair,width=.55):
    c.setStrokeColor(colors.HexColor(stroke))
    c.setLineWidth(width);c.line(x,H-top,stop,H-top)
def section(y,num,title,section):
    text(L,y,num,12,'Helvetica-Bold',teal)
    text(L+25,y,title,15,'Hei',navy)
    text(R,y,section,9,'Hei',muted,'right')
def prose(y,s,dy=17,size=11):
    for i,l in enumerate(s): text(L,y+dy*i,l,size)
def grid(y,headers,rows,cols,widths):
    rule(y-16,stroke=navy,width=.8)
    for r,row in enumerate([headers,*rows]):
        top=y+22*r
        for j,item in enumerate(row):
            size=9.7 if r==0 else 10.8
            face='Hei' if r==0 else ('Helvetica-Bold' if j==len(cols)-1 else 'Song' if j==0 else 'Helvetica')
            assert fm.stringWidth(item,face,size)<=widths[j],(item,face)
            text(cols[j],top,item,size,face,muted if r==0 else (teal if j==len(cols)-1 else navy),'left' if j==0 else 'right')
        rule(top+7)
rule(31,stroke=teal,width=2.1)
text(L,51,'电子信息专业硕士学位论文',10,'Hei',teal)
text(R,51,'研究成果摘要     2026.12',10,'Hei',muted,'right')
text(L,91,'基于执行反馈的知识图谱问答方法研究',23,'SongBold',navy)
prose(119,['比较两个对象时，中途多查一次可能使模型选错对象。若先后次序改变，模型还可能重复查询。',
           '本文利用执行反馈确定哪些结果仍可使用，训练小模型在偏离后继续求解，复用已完成的分支。'],18,11.2)
section(177,'01','从实际偏离中学习继续求解','第 3.3 节与第 4.12 节')
prose(200,['保留首次偏离操作和反馈，按实际结果编号重建后续依赖，逐步执行并核验答案。由此构造',
           '418 对样本，用于 Qwen2.5-3B-Instruct 的 LoRA 续训。以下为 KQA Pro 两个种子的均值。'])
grid(252,['问答起点','普通续训 A','重复动作 E','恢复监督 C'],[
    ['从头作答 · 2,000 题','78.775%','79.350%','83.500%'],
    ['正常接续 · 280 题','34.46%','35.18%','45.18%'],
    ['偏离接续 · 280 题','6.61%','9.46%','39.46%']], [L,L+294,L+404,R],[188,88,95,92])
prose(346,['从头作答时，恢复组较普通组准确率提高 4.725 个百分点。另取 280 道可接续的失败题，',
           '恢复组与重复动作组学习相同的后续目标，从同一偏离状态作答时相差 30.00 个百分点。'])
section(410,'02','复用已完成的分支，减少重复查询','第 3.6 至 3.7 节与第 4.14 节')
prose(434,['按计算依赖和执行值识别已经完成的操作，只补齐缺失节点。在 371 条真实失败历史上，',
           '构造目标的调用数从按序找回的 2,017 次降至 1,762 次。再从同一恢复模型出发配对续训。'])
grid(488,['分支逆序 · 128 题','保序匹配 L','依赖图复用 G','组间差异'],[
    ['三项联合达标率','8.20%','80.47%','+72.27 pp'],
    ['每次作答追加调用','4.32','3.71','-14.12%'],
    ['答案准确率','94.92%','94.53%','-0.39 pp']], [L,L+260,L+389,R],[184,92,106,90])
text(L,580,'三项达标要求答案正确、依赖表达式匹配、调用数达到固定参考表达式下的最少次数。pp 表示百分点。',9.1,'Song',muted)
prose(605,['逆序题中，两组都答对的 236 次配对，追加调用由 864 次降至 701 次。真实失败历史上，',
           '发生重算的比例从 57.55% 降至 47.04%，答案准确率为 35.85% 和 35.98%。另取 128 题',
           '从头作答，两组准确率分别为 82.81% 和 80.47%。'])
section(685,'03','雷达资料中的部件与工况选择','第五章与附录 A')
prose(710,['同一批雷达资料按部件和工况组织后，96 题中正文正确数由 73 增至 80，参数错绑由 17 题',
           '降至 11 题。自主查询在真实开发题上仍未答对。真实开发程序的 28 次记录查询都需要筛选',
           '部件，合成训练的 672 次查询均未涉及这一步。'])
rule(782,stroke=teal,width=1)
text(L,803,'上表为固定语料重训和重复动作组补测结果。下表比较两种多步恢复目标的训练效果。',9,'Song',muted)
text(R,803,'1 / 1',9,'Helvetica',muted,'right')
c.showPage()
c.save()
