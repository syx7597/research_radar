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
prose(119,['多步查询中，一次额外操作就可能改变后续步骤引用的对象。本文利用执行反馈和参考程序，',
           '训练小模型从偏离状态继续求解，进一步在构造训练目标时复用已完成的分支。'],18,11.4)
section(178,'01','从真实偏离历史中学习继续求解','第 3.3 节与第 4.12 节')
prose(201,['以初始模型的真实失败轨迹为起点，保留首次分歧及返回结果，重新映射后续动作的依赖。',
           '执行器逐步验证接续目标，形成 418 对样本，用于 Qwen2.5-3B-Instruct 的 LoRA 微调。'])
grid(254,['评价起点','普通续训 A','重复动作 E','恢复监督 C'],[
    ['完整问答 · 2,000 题','78.775%','79.350%','83.500%'],
    ['正常接续 · 280 题','34.46%','35.18%','45.18%'],
    ['偏离接续 · 280 题','6.61%','9.46%','39.46%']], [L,L+294,L+404,R],[188,88,95,92])
text(L,345,'KQA Pro 项目划分，两个续训种子取平均。完整问答使用重训模型，E 组为原留出集补测。',9.2,'Song',muted)
prose(370,['恢复组完整问答准确率比普通组高 4.725 个百分点。在从头作答的轨迹中，恢复组有 113 道题',
           '至少一次沿用先前结果、绕开额外查询并按参考依赖答对。普通组和重复组分别为 1 道和 6 道。',
           '在另外 280 题的相同偏离状态下，恢复组比监督目标相同的重复组高 30.00 个百分点。'])
section(445,'02','复用已完成分支，减少重复查询','第 3.6 节与第 4.13 节')
prose(469,['模型先完成了参考程序中靠后的分支时，构造器按有序表达式检索已有结果，核验其内容，',
           '只执行仍然缺少的节点。371 个交接状态均在原调用预算内完成目标构造。'])
grid(522,['程序结构','按序找回','跳步保序匹配','依赖图复用'],[
    ['全体 · 371 题','2,017','1,803','1,762'],
    ['含多输入操作 · 191 题','1,175','961','920'],
    ['其余 · 180 题','842','842','842']],[L,L+285,L+403,R],[185,85,104,89])
text(L,613,'表中为离线追加调用总数，含最终提交。跳步保序匹配与从头作答的路径统计均为事后分析。',9.2,'Song',muted)
prose(637,['图复用比按序找回节省 12.64% 的调用，比跳步保序匹配再节省 2.27%。额外节省的 41 次调用',
           '全部来自多输入程序，这类程序可以直接沿用提前完成的分支。'])
section(696,'03','雷达参数查询中的条件与部件选择','第五章与附录 A')
prose(720,['在 96 道资料问答中，条件绑定使正文正确数由 73 增至 80。两位 AI 独立复判 9 道差异题，',
           '18 份正文中有 17 份与原判一致。待确认项不计正确时，条件绑定仍净增 6 题。两位对 24 道',
           '抽样题的核心答案均与参考相符。真实开发题和受控接续均未答对，专业查询仍需加强部件筛选。'])
rule(785,stroke=teal,width=1)
text(L,804,'完整结果见学位论文第 4.12 节、第 4.13 节及第五章。',9,'Song',muted)
text(R,804,'1 / 1',9,'Helvetica',muted,'right')
c.showPage()
c.save()
