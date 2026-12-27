"""Join the evaluation output to the answer key only after retrieval and write a portable report."""
import json
from pathlib import Path
from checklist import build_manual

TOOLS=Path(__file__).resolve().parent
TESTS=TOOLS.parent/'test-files/rag-retrieval-230.jsonl'

def build(out, sample=False):
    info=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    for stage in info['stages']:
        if stage['key']=='book':
            stage['summary']=stage['summary'].split(' using ')[0]
    records=[json.loads(s) for s in TESTS.read_text(encoding='utf8').splitlines() if s]
    byid={r['Test ID']:r['User Query'] for r in records}
    manual=build_manual(byid)
    data={}
    if any(s['key']=='queries' and s['ok'] for s in info['stages']):
        data={r['id']:r for r in map(json.loads,(out/'retrieval.jsonl').read_text(encoding='utf8').splitlines())}
    rows=[]
    for r in records:
        rid=r['Test ID']
        got=data.get(rid)
        keys=r['Reference chunk keys']
        wanted=set(keys)
        first=r['First rank targets']
        row=dict(id=rid,title=r['Expected Topic'],q=r['User Query'],group=r['Category'],level=r['Difficulty'],
                 mode=r['Mode'],setup=r['Source reference'],prior=r['Prior test IDs'],want=r['Expected Behaviour'],
                 evidence=r['Expected Chunk Content'],targets=keys,first=first,visual=r['Visual check'],
                 snippets=[dict(key=t['key'],text=t['text']) for t in r['Reference spans']])
        state='No run'
        if got:
            cited=set(got['cited'])
            hit=set(got['hybrid'])
            if wanted:
                state='All cited' if wanted<=cited else 'Partial' if wanted & cited else 'Missed'
            elif r['Mode']=='Abstain':
                state='Declined' if got['abstained'] and not cited else 'Check refusal'
            else:
                state='Clarified' if got['route']=='clarify' else 'Review choice'
            row.update({k:got[k] for k in ('route','answer','hybrid','cited','pages','abstained')})
            row.update(full5=bool(wanted and wanted<=hit),any5=bool(wanted & hit),
                       top1=bool(first and got['hybrid'] and got['hybrid'][0] in first),
                       extra=sorted(cited-wanted),missing=sorted(wanted-cited))
        row['state']=state
        rows.append(row)
    payload=dict(sample=sample,info=info,rows=rows,manual=manual,scored=bool(data))
    text=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    page=TOOLS.parent/'TEST-GUIDE.html' if sample else out/'report.html'
    template=(TOOLS/'guide.tpl').read_text(encoding='utf8')
    assert template.count('@@DATA@@')==1
    page.write_text(template.replace('@@DATA@@',text),encoding='utf-8')
    return page

