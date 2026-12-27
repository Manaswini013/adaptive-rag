"""Exercise the chosen local backend on disposable copies and build an offline report."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parents[1]
FILES = BASE / 'test-files'
CASES = FILES / 'rag-retrieval-230.jsonl'
BOOK = FILES / '100 aptitude trick(102pgs)s.pdf'
POSTER = FILES / '7aa87a68-f9dd-4050-af76-2e302b0cb326.webp'
MINI = 'sentence-transformers/all-MiniLM-L6-v2'


def fixture_check():
    for file, digest in [
        (BOOK, '7bc1bfc2980d1831cc26d5399366a91622591b6f1923cb3c7e3514b32c7e5142'),
        (POSTER, 'bf59acda7d66911eeb4b59c3dbe9b40342dc0fd107c28e011abd2d864ead81a9'),
        (CASES, 'e31e22256cb28a44c773fbed2941ae37323fa11813c4c803e43cf1abfa94dcaa'),
    ]:
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f'{file.name} differs from the reference copy. Extract the kit again.')


def prepare(backend, work):
    # Never import a live profile, previous indexes, chats or evaluation history.
    for folder in ['app', 'scripts', 'tests', 'eval']:
        for p in (backend / folder).rglob('*.py'):
            if 'runs' in p.parts or '__pycache__' in p.parts:
                continue
            dest = work / p.relative_to(backend)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    shutil.copyfile(backend/'eval/dataset.jsonl', work/'eval/dataset.jsonl')
    (work/'eval/corpus').mkdir(exist_ok=True)
    for name in ['helios_project_report.pdf','harbour_open_day_notes.txt',
                 'northbridge_lab_directory.txt','aster_funding_policy.md']:
        shutil.copyfile(backend/'eval/corpus'/name, work/'eval/corpus'/name)
    shutil.copyfile(BASE/'tools/demo_checks.py', work/'demo_checks.py')
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith(('RAG_', 'PYTHONPATH', 'PYTHONHOME', 'PYTEST_'))}
    env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
               PYTHONUNBUFFERED='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', RAG_DATA_DIR=str(work/'scratch'),
               RAG_IMAGE_CAPTION='cached',
               RAG_LOCAL_LLM_MODEL='', RAG_EMBEDDING_MODEL=MINI, RAG_ALLOW_FALLBACK_EMBEDDER='false',
               HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1', ANONYMIZED_TELEMETRY='False',
               OTEL_SDK_DISABLED='true', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='2', HF_HUB_DISABLE_PROGRESS_BARS='1')
    return env


def run_step(label, args, work, env, out, key):
    print(f'\n{label}', flush=True)
    start = time.monotonic()
    log = out / (key+'.log')
    with log.open('w', encoding='utf-8') as f:
        proc = subprocess.Popen([sys.executable, '-m', *map(str, args)], cwd=work, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, encoding='utf-8', errors='replace')
        for line in proc.stdout:
            f.write(line)
            f.flush()
            if line.startswith(('PASS ', 'FAIL ', 'B1_', 'B2_', 'B3_', 'B4_', 'B5_', 'B6_', 'P ', 'I ')) or re.match(r'^\d+ \{', line):
                print('  ' + line[:105].strip(), flush=True)
        code = proc.wait()
    seconds = round(time.monotonic() - start, 1)
    result = dict(key=key, title=label, ok=code==0, log=log.name, seconds=seconds, summary='See log')
    lines = log.read_text(encoding='utf-8').strip().splitlines()
    try:
        if key == 'backend':
            xml = ET.parse(out/'tests.xml')
            nodes = xml.findall('.//testcase')
            counts = {k:sum(x.find(k) is not None for x in nodes) for k in ['failure','error','skipped']}
            result['summary'] = (f'{len(nodes)-sum(counts.values())} passed, {counts["skipped"]} skipped, '
                                 f'{counts["failure"]+counts["error"]} failed or errors')
            if not nodes:
                result['ok'] = False
        elif key in ('records','retrieval'):
            text = '\n'.join(lines)
            raw = text[text.index('{\n  "model"'):]
            r = json.JSONDecoder().raw_decode(raw)[0]
            if key=='records':
                result['summary']=f'{sum(r["correct"].values())}/{r["per_category"]*3} ticket lookups'
            else:
                result['summary']=f'{r["correct"]}/{r["total"]} synthetic checks'
        elif key == 'experiments':
            src = work/'eval/results'
            info = json.loads((src/'latest.json').read_text(encoding='utf8'))
            result['summary']=f'{info["questions"]} questions × {len(info["baselines"])} retrieval methods'
            result['baselines']=[{k:v for k,v in b.items() if k in ('baseline','accuracy','recall@5','mrr')} for b in info['baselines']]
            shutil.copytree(src, out/'comparison')
        elif key=='queries':
            rows=[json.loads(s) for s in (out/'retrieval.jsonl').read_text(encoding='utf8').splitlines() if s]
            refs=[json.loads(s) for s in CASES.read_text(encoding='utf8').splitlines() if s]
            if len(rows)!=230 or len(refs)!=230 or any(a['id']!=b['Test ID'] or a['query']!=b['User Query'] or
                    sorted(a['targets'])!=sorted(b['Reference chunk keys']) for a,b in zip(rows,refs)):
                raise ValueError('Missing or mismatched questions')
            supported=[r for r in rows if r['targets']]
            covered=sum(set(r['targets'])<=set(r['cited']) for r in supported)
            result['summary']=f'230 queries scored · {covered}/{len(supported)} with all reference chunks cited'
        else:
            result['summary']=next(s for s in reversed(lines) if ' checks passed' in s)
    except Exception as exc:
        result['ok']=False
        result['summary']='Could not verify completion. See log.'
        with log.open('a',encoding='utf8') as f:
            f.write(f'\nResult validation error: {exc}\n')
    print('  '+ ('Completed' if result['ok'] else 'Check log') + f' in {seconds}s | '+result['summary'])
    if not result['ok']:
        print('  '+str(log))
        for s in lines[-5:]:
            print(s[:240])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project', type=Path, help='Folder containing start-app.bat')
    p.add_argument('--no-loopback', action='store_true',help='Skip localhost launcher tests when sockets are disabled')
    p.add_argument('--no-open', action='store_true')
    p.add_argument('--local-model', type=Path, help='Directory containing a local copy of MiniLM')
    p.add_argument('--local-vision', type=Path, help='Directory containing the optional caption model')
    args=p.parse_args()
    backend=args.project.resolve()/'backend'
    if not (backend/'tests/test_workspace.py').is_file() or not (backend/'eval/check_queries.py').is_file():
        sys.exit('Choose the v12 project root. It must contain start-app.bat and the backend folder.')
    fixture_check()
    out=BASE/'reports'/dt.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    print('Report folder:',out, flush=True)
    stages=[
      ('Backend and feature tests', ['pytest','-q','tests','--tb=short','--junitxml',out/'tests.xml'], 'backend'),
      ('230 retrieval questions', ['eval.check_queries',CASES,BOOK,POSTER,'--output',out/'retrieval.jsonl'], 'queries'),
      ('PDF answers and page citations', ['eval.check_study_pdf',BOOK], 'book'),
      ('Local chat scenarios', ['demo_checks',FILES], 'demo'),
      ('Similar names and identifiers', ['eval.check_retrieval'], 'retrieval'),
      ('500-row table with missing values', ['eval.check_orders','--seed','731','--size','500','--sample','30'], 'records'),
      ('Compare six retrieval methods', ['eval.run_experiments','--thresholds'], 'experiments'),
    ]
    if args.no_loopback:
        stages[0][1].append('--ignore=tests/test_launcher.py')
    summary=dict(loopback=not args.no_loopback,system=platform.system(), python=platform.python_version(), model=MINI,
                 created=dt.datetime.now().astimezone().isoformat(timespec='minutes'), stages=[])
    if not (BASE/'tools/guide.tpl').is_file():
        sys.exit('Missing report template. Extract the entire test ZIP.')
    with tempfile.TemporaryDirectory(prefix='rag9-',ignore_cleanup_errors=True) as tmp:
        work=Path(tmp)
        env=prepare(backend,work)
        if args.local_model:
            env['RAG_EMBEDDING_MODEL']=str(args.local_model.resolve())
        if args.local_vision:
            env['RAG_VISION_DIR']=str(args.local_vision.resolve())
        for i,(label,cmd,key) in enumerate(stages,1):
            print(f'[{i}/{len(stages)}]',end=' ',flush=True)
            summary['stages'].append(run_step(label,cmd,work,env,out,key))
            (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    from report import build
    page=build(out)
    print('\nOpen',page)
    if not args.no_open and os.name=='nt':
        try:
            os.startfile(str(page))
        except OSError:
            print('Open report.html manually in a browser.')
    if any(not s['ok'] for s in summary['stages']):
        print('One or more stages need review. See the report and stage logs.')
        return 1
    print('All stages completed. Inspect coverage and unanswered questions in the report.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
