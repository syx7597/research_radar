"""Build PDF and Markdown from this folder with an offline TeX cache and Pandoc.
python3 -B build.py <original-project-root>
The original project is used only to locate preinstalled build tools and style assets.
"""
from pathlib import Path
import os, sys, shutil, re, subprocess, tempfile, json
src = Path(__file__).resolve().parent
output=src.parent
repo=Path(sys.argv[1]).expanduser().resolve()
tectonic=repo/'cache/thesis_build_tools/tectonic_0.17.0/tectonic'
pandoc=repo/'cache/paper_build_tools/pandoc'
style=repo/'cache/paper_build_tools/ieee.csl'
meta=json.loads((src/'metadata.json').read_text())
tables=(src/'generated_tables.tex').read_text()
macros=dict(re.findall(r"\\newcommand\{\\([^}]+)\}\{%\n(.*?)\n\}\n",tables,re.S))
if len(macros)!=8:raise RuntimeError('Table inventory')
keys=set(re.findall(r'@\w+\{([^,]+),',(src/'references.bib').read_text()))
if len(keys)!=14:raise RuntimeError('References')
def markdown(code,tmp):
    zh=code=='zh'
    body=(src/f'manuscript_{code}.tex').read_text()
    used={k.strip() for values in re.findall(r"\\cite\{([^}]+)\}",body) for k in values.split(',')}
    if used!=keys:raise RuntimeError('Missing or unused references')
    for name,table in macros.items():
        body=body.replace('\\'+name,table.replace(r'\end{tabular}%',r'\end{tabular}'))
    fig=r'\begin{figure}\centering\includegraphics{assets/method_'+code+'.png}'+r'\caption{'+meta['figure_captions'][code]+r'}\end{figure}'
    body=body.replace(r'\input{method_figure_'+code+'.tex}',fig)
    ref=dict(re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}',(tmp/f'paper_{code}.aux').read_text()))
    body=re.sub(r'\\ref\{([^}]+)\}',lambda m:ref[m[1]],body)
    body=re.sub(r'\\label\{[^}]+\}', '',body)
    counter={'figure':0,'table':0}
    def label(m):
        k=m[1]
        counter[k]+=1
        unit=('表' if zh else 'Table ') if k=='table' else ('图' if zh else 'Figure ')
        return m[0].replace(r'\caption{',r'\caption{'+unit+str(counter[k])+('　' if zh else '. '),1)
    body=re.sub(r'\\begin\{(table|figure)\}(.*?)\\end\{\1\}',label,body,flags=re.S)
    body=body.replace(r'\begin{abstract}',r'\section*{'+('摘要' if zh else 'Abstract')+'}').replace(r'\end{abstract}','')
    body=re.sub(r'\\begin\{equation\}(.*?)\\end\{equation\}',lambda m:r'\['+m[1]+r'\]',body,flags=re.S)
    body=re.sub(r'\\begin\{align\}(.*?)\\end\{align\}',lambda m:r'\[\begin{aligned}'+m[1]+r'\end{aligned}\]',body,flags=re.S)
    body+='\n'+r'\section*{'+('参考文献' if zh else 'References')+'}\n'
    res=subprocess.run([str(pandoc),'--from=latex','--citeproc','--bibliography='+str(src/'references.bib'),'--csl='+str(style),
                  '--resource-path='+str(output),'--metadata=lang:'+('zh-CN' if zh else 'en-US'),
                  '--to=markdown+tex_math_dollars+pipe_tables-simple_tables-multiline_tables-grid_tables','--wrap=none'],
                  cwd=output,check=True,input=body,capture_output=True,text=True)
    if res.stderr:print(res.stderr)
    text=re.sub(r'(?m)^(#{1,6} .+?)\s+\{[^}\n]*\}$',r'\1',res.stdout)
    text='\n'.join(line for line in text.splitlines() if not line.strip().startswith(':::'))
    text=re.sub(r'(?m)^(: )((?:表|Table )\d+.*)$',r'*\2*',text)
    text=re.sub(r'(?m)^#', '##',text)
    text=re.sub(r'(?m)^##### (.+)$',r'**\1**',text)
    ordered_keys=re.findall(r'\\bibcite\{([^}]+)\}',(tmp/f'paper_{code}.aux').read_text())
    urls={m[1]:re.findall(r'\\url\{([^}]+)\}',m[2]) for m in re.finditer(r'@\w+\{([^,]+),(.*?)(?=\n@\w+\{|\Z)',(src/'references.bib').read_text(),re.S)}
    def reference(match):
        i=int(match[1])
        key=ordered_keys[i-1]
        destinations=urls[key]
        labels=['论文' if zh else 'Paper','方法正文' if zh else 'Methods'] if key=='xu2026graphwalker' else ['来源' if zh else 'Source','预印本' if zh else 'Preprint']
        links=' · '.join('['+name+']('+url+')' for name,url in zip(labels,destinations))
        return r'\['+str(i)+r'\] '+match[2]+' '+links
    text,count=re.subn(r'(?m)^\[\\\[(\d+)\\\] \]\{\.csl-left-margin\}\[(.*)\]\{\.csl-right-inline\}$',reference,text)
    if count!=14:raise RuntimeError('Bad reference count')
    text=text.replace('pp. 62884--62913','pp. 62884–62913').replace('pp. 6101--6119','pp. 6101–6119').replace('pp. 627--635','pp. 627–635').replace('pp. 40477--40491','pp. 40477–40491')
    text=re.sub(r'(?m)^!\[(.*?)\]\((.*?)\)(?:\{.*\})?$',r'![\1](\2)\n\n*\1*',text)
    text=re.sub(r'\$\$(.*?)\$\$',lambda m:'\n\n$$\n'+m[1].strip()+'\n$$\n\n',text,flags=re.S)
    text=re.sub(r'\n{3,}','\n\n',text)
    text='# '+meta['titles'][code]+'\n\n'+('研究稿 · 2026 年 12 月 13 日' if zh else 'Research draft · 13 December 2026')+'\n\n'+text.strip()+'\n'
    if not all(k in text for k in ('GraphWalker','OEC','4.725','20.59','33.72','30.00','24.64','35.36','29.64','30.36','280','5.952','4.405','4.150','0.575','3.214','154/544','20.75','7,869,002','assets/method_'+code+'.png')):raise RuntimeError('Missing results or diagram')
    (output/f'manuscript_{code}.md').write_text(text)
with tempfile.TemporaryDirectory() as tmpdir:
    tmp=Path(tmpdir)
    shutil.copytree(repo/'cache/tectonic',tmp/'cache')
    for lang in ['zh','en']:
        subprocess.run([str(tectonic),'--only-cached','--untrusted','--keep-logs','-k','--outdir',str(tmp),f'paper_{lang}.tex'],
            cwd=src,env=dict(os.environ,TECTONIC_CACHE_DIR=str(tmp/'cache')),check=True)
        log=(tmp/f'paper_{lang}.log').read_text(errors='replace')
        if re.search(r'Missing character:|Overfull \\|undefined references|(?:Reference|Citation) .+ undefined',log):
            raise RuntimeError('Check LaTeX log')
        shutil.copyfile(tmp/f'paper_{lang}.pdf',output/f'recovery_supervision_{lang}.pdf')
        markdown(lang,tmp)
