"""End-to-end examples through the FastAPI routes, isolated from any live account."""
import json
from pathlib import Path
import sys
from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app

files=Path(sys.argv[1])
q={r['Test ID']: r['User Query'] for r in map(json.loads,(files/'rag-retrieval-230.jsonl').read_text(encoding='utf-8').splitlines())}
checks=[]

def check(name, ok, r):
    checks.append(bool(ok))
    print('PASS' if ok else 'FAIL',name)
    if not ok:
        print(str(r.get('answer',r))[:650])

def upload(name):
    path=next(files.glob(name))
    result=api.post('/api/documents',files={'files':(path.name,path.read_bytes())}).json()['results'][0]
    if not result['ok']:
        raise ValueError(result)
    return result['document']['id']

def ask(message, docs=None, **kw):
    res=api.post('/api/chat',json={'message':message,'document_ids':docs,**kw})
    res.raise_for_status()
    a=res.json()
    assert not a['details'].get('external_api_calls')
    if docs:
        assert all(c['document_id'] in docs for c in a['citations'])
    return a

def has(a, page, *words):
    return not a['abstained'] and page in {c['page_start'] for c in a['citations']} and all(w.casefold() in a['answer'].casefold() for w in words)

cfg=Settings()
with TestClient(create_app(cfg)) as api:
    book,image=upload('100*.pdf'),upload('*.webp')
    a=ask('7. What is the ratio?', [book])
    check('Ambiguous ratio asks for clarification',a['details']['route']=='clarify' and not a['citations'],a)
    b=ask('page 13',[book],conversation_id=a['conversation_id'])
    check('A page number resolves the ratio',has(b,13,'7','3'),b)
    a=ask('6. Give the formula for finding boat speed using upstream and downstream speeds.',[book])
    check('Boat speed comes from page 50',has(a,50,'upstream','downstream','/ 2'),a)
    a=ask('1. Give the formula for direct proportion and cite its source.',[book])
    check('Direct proportion comes from page 4',has(a,4,'direct proportion','='),a)
    a=ask('whats the image about',[image])
    check('Poster OCR retrieves both phrases',bool(a['citations']) and all(w in a['answer'].lower() for w in ['dream','big','achieve','more']),a)
    a=ask(q['R002'],[book])
    check('Wine calculation uses the PDF rule',has(a,14,'729'),a)
    mid=a['message_id']
    path=f'/api/messages/{mid}/memory'
    api.post(path,json={'saved':True}).raise_for_status()
    found=api.post('/api/memory/search',json={'query':'repeated dilution of a beverage'}).json()['items']
    check('Search a saved question by meaning',found and found[0]['message_id']==mid,a)
    b=ask(q['R003'],[book],context_id=mid)
    check('New chat resolves N from saved context',has(b,14,'number of processes') and b['conversation_id']!=a['conversation_id'],b)
    b=ask(q['R004'],[book],context_id=mid)
    check('Another new chat changes three draws to five',has(b,14,'590.49') and b['conversation_id']!=a['conversation_id'],b)
    check('Poster-only scope hides a PDF context',not api.post('/api/memory/search',json={'document_ids':[image]}).json()['items'],a)
    api.post(path,json={'saved':False}).raise_for_status()
    check('Removing a context clears recall',not api.post('/api/memory/search',json={}).json()['items'],a)
    a=ask(q['R193'],[book,image])
    check('Unsupported fact is declined',a['abstained'] and not a['citations'],a)
    py=upload('python-demo.pdf')
    for query,page,words in [
         ('Which programming language is commonly used for AI, automation and data analysis?',1,['python']),
         ('What is the purpose of input()?',2,['input()', 'string']),
         ('How can I insert another element into an existing list?',3,['insert()'])]:
        a=ask(query,[py])
        check(query,has(a,page,*words),a)
    a=ask('What does this code do?',[py])
    check('Missing code triggers clarification',a['details']['route']=='clarify',a)
    station=upload('atlas.txt')
    a=ask('When does the office close?',[station])
    path=f"/api/messages/{a['message_id']}/feedback"
    api.post(path,json={'vote':'missed'}).raise_for_status()
    b=ask('When does the office close?',[station])
    check('Rating widens the next retrieval',b['details']['steps'][0]['stage']=='hybrid' and b['details']['features']['feedback']['widen'] and '17:30' in b['answer'],b)
    api.post(path,json={'vote':'clear'}).raise_for_status()
    b=ask('When does the office close?',[station])
    check('Undo removes feedback from retrieval',not b['details']['features'].get('feedback'),b)
    a=ask('When did Atlas open?\nWhen does the office close?\nWho is the mayor of Jupiter?',[station],mode='research')
    check('Multi-part answer marks the gap',all(w in a['answer'] for w in ('2018','17:30','Still unresolved')) and len(a['citations'])==2,a)
    d1,d2=upload('returns-A.txt'),upload('returns-B.txt')
    a=ask('What is the refund period?',[d1,d2])
    check('Both refund policies are cited',a['details']['route']=='source_conflict' and {c['document_id'] for c in a['citations']}=={d1,d2},a)
    b=ask('What is the refund period?',[d2])
    check('A single selected policy resolves the conflict','30 days' in b['answer'] and '14 days' not in b['answer'] and b['citations'],b)
    a=ask('1000 * (1 - 100/1000)^5',mode='calculator')
    check('Calculator',a['answer']=='= 590.49',a)
    a=ask('1 / 0',mode='calculator')
    check('Invalid arithmetic is rejected',a['abstained'],a)

print(f'{sum(checks)}/{len(checks)} checks passed')
sys.exit(int(not all(checks)))
