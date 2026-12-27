"""Optional browser smoke test against a disposable local app and the bundled UI."""
import os
import argparse
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import httpx
from playwright.sync_api import sync_playwright, expect


def run(busy_port=False):
    backend = Path(__file__).resolve().parent.parent
    with socket.socket() as other, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        if busy_port:
            try:
                other.bind(("127.0.0.1", 8000))
                other.listen()
            except OSError:
                # A real local service may already be using this port. Leave it alone.
                other.close()
        port_file = Path(tmp) / ".server-port"
        env = dict(os.environ, RAG_DATA_DIR=tmp, RAG_LOCAL_LLM_MODEL="")
        proc = subprocess.Popen([sys.executable, "-m", "scripts.serve", "--no-browser"],
                                cwd=backend, env=env)
        try:
            with httpx.Client(trust_env=False, timeout=5) as client:
                for _ in range(600):
                    if proc.poll() is not None:
                        raise RuntimeError("Local app exited during startup")
                    if not port_file.is_file():
                        time.sleep(0.25)
                        continue
                    try:
                        port = int(port_file.read_text(encoding="ascii"))
                    except ValueError:
                        time.sleep(0.1)
                        continue
                    if busy_port:
                        assert port != 8000
                    base = f"http://127.0.0.1:{port}"
                    try:
                        health = client.get(base + "/api/health").raise_for_status().json()
                        assert health["documents"] == 0
                        print("Running with", health["embedding_model"])
                        break
                    except httpx.ConnectError:
                        time.sleep(0.5)
                else:
                    raise TimeoutError("The local app did not start within five minutes")
            repeat = subprocess.run([sys.executable, "-m", "scripts.serve", "--no-browser"],
                                    cwd=backend, env=env, text=True, capture_output=True, timeout=15)
            assert repeat.returncode == 0 and "already running" in repeat.stdout and base in repeat.stdout, repeat
            print("Second launch reused", base)
            with sync_playwright() as p:
                browser=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--disable-dev-shm-usage'])
                page=browser.new_page(viewport={'width':1440,'height':960})
                page.set_default_timeout(60000)
                problems=[]
                page.on('pageerror',lambda e:problems.append(str(e)))
                page.on("response", lambda r: problems.append(f"status {r.status} {r.url}") if r.status>=400 and 'favicon' not in r.url else None)
                page.goto(base,wait_until='networkidle')
                files=[str(x.resolve()) for x in (backend / 'eval' / 'corpus').glob('*')]
                page.locator('input[type=file]').set_input_files(files)
                page.locator('.scope-btn').wait_for()
                page.wait_for_function('''() => document.querySelector('.scope-btn')?.getAttribute("data-ready")==="4"''')
                print('Uploaded four documents')
                def ask(text):
                    with page.expect_response("**/api/chat") as resp:
                        page.get_by_label("Message",exact=True).fill(text)
                        page.get_by_label("Message",exact=True).press("Enter")
                    r=resp.value.json()
                    print(text, r.get('details',{}).get('route'),r.get("answer","")[:170])
                    return r
                q="In which city is the laboratory of the scientist who leads the Helios Project located?"
                r=ask(q)
                assert 'Tromsø' in r['answer'] and len(r['citations'])==2 and 'Darwin' not in r['answer']
                page.locator('button.cite').first.click()
                expect(page.locator('.source-body mark').first).to_be_visible()
                page.get_by_label('Close source').click()
                print('Citation and source highlight verified')
                page.get_by_role('button',name='New chat').click()
                page.locator('.scope-btn').click()
                page.get_by_label("aster_funding_policy.md").check()
                page.locator('.scope-btn').click()
                r=ask("What does policy DR-7 say about raw recordings?")
                assert 'seven years' in r["answer"] and all(c["filename"]=="aster_funding_policy.md" for c in r["citations"])
                page.locator('.scope-btn').filter(has_text='aster_funding_policy.md').wait_for()
                r=ask("Who designed the waterproof connector?")
                assert r['abstained']
                page.get_by_role('button',name='Research results').click()
                page.locator('table.results').first.wait_for()
                page.locator('.history-item').first.click()
                page.locator('.scope-btn').filter(has_text='aster_funding_policy.md').wait_for()
                with page.expect_response('**/api/chat') as rp:
                    page.get_by_role('button',name='Search more widely').last.click()
                retry=rp.value
                assert retry.json()['abstained'] and retry.request.post_data_json['document_ids'] and retry.request.post_data_json['broaden']
                print('Restored document scope after navigation and retried within it.')
                assert not problems,problems
                browser.close()
            print('Browser smoke test passed')

        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--busy-port", action="store_true", help="Keep port 8000 occupied during startup")
    run(parser.parse_args().busy_port)
