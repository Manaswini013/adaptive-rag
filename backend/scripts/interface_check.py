"""Run from backend using python -m scripts.interface_check with Playwright and Chromium.
Only the temporary application and its simulated loopback model receive requests.
"""
import os
import tempfile, socket, threading, time
from pathlib import Path
import uvicorn,httpx
from playwright.sync_api import sync_playwright
from tests.conftest import make_settings
from tests.test_ollama_fallback import stub, MODEL, QUESTION, REPLY
from app.main import create_app
from tests.test_passages import pdf_bytes
from contextlib import contextmanager


def run():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path, contextmanager(stub.__wrapped__)() as ollama:
        cfg=make_settings(Path(path)/"store")
        cfg.ocr_mode="off"
        cfg.local_llm_model=MODEL
        cfg.local_llm_url=ollama.url
        app=create_app(cfg)
        sock=socket.socket()
        sock.bind(('127.0.0.1',0))
        url='http://127.0.0.1:'+str(sock.getsockname()[1])
        server=uvicorn.Server(uvicorn.Config(app,log_level='error',host='127.0.0.1'))
        t=threading.Thread(target=lambda:server.run(sockets=[sock]),daemon=True)
        t.start()
        for _ in range(200):
            if server.started:break
            time.sleep(.05)
        assert server.started
        with httpx.Client(base_url=url,trust_env=False,timeout=120) as c:
            for name,blob in [('station.pdf',pdf_bytes(['Atlas is a research station in Norway. Atlas opened in 2018.'])),('python-demo.pdf',Path('../test-files/python-demo.pdf').read_bytes())]:
                assert c.post('/api/documents',files={'files':(name,blob)}).json()['results'][0]['ok']
        with sync_playwright() as p:
            b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'),headless=True,args=['--disable-dev-shm-usage'])
            page=b.new_page(viewport={'width':1200,'height':760},color_scheme='dark')
            page.set_default_timeout(20000)
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(url)
            switch=page.get_by_role('switch',name='Ollama fallback')
            assert switch.get_attribute('aria-checked')=='true'
            def ask(q):
                page.get_by_label('Message',exact=True).fill(q)
                with page.expect_response('**/api/chat') as response:
                    page.get_by_label('Send',exact=True).click()
                assert response.value.ok
                print(q,response.value.json()['details']['route'])
                return response.value.json()
            dialog=page.get_by_role('dialog',name='Use Ollama for this answer?')
            def choose(button):
                with page.expect_response('**/api/messages/*/fallback') as r:
                    if button == 'Escape':
                        page.keyboard.press('Escape')
                    else:
                        dialog.get_by_role('button',name=button,exact=True).click()
                assert r.value.ok, r.value.text()
                dialog.wait_for(state='hidden')
                data=r.value.json()
                page.get_by_label('Send',exact=True).wait_for()
                print('choice',button,data['details']['route'])
                return data
            def fallback_calls():
                return sum('system' in c for c in ollama.calls)

            page.get_by_label("Light mode").click()
            page.set_viewport_size({"width":390,"height":815})
            page.set_viewport_size({"width":1200,"height":760})
            missed=ask(QUESTION)
            assert missed['abstained'] and missed['details']['ollama_offer']
            dialog.wait_for()
            assert QUESTION in dialog.inner_text() and 'general knowledge' in dialog.inner_text()
            assert page.evaluate("document.activeElement.innerText")=="Cancel"
            assert dialog.is_visible()
            assert not ollama.calls and not ollama.tags
            assert choose("Cancel")["abstained"]
            assert not ollama.calls and not ollama.tags
            assert page.locator('.msg.assistant').count()==1
            assert not page.locator('.ollama-notice').count()
            ask(QUESTION)
            dialog.wait_for()
            assert choose("Search again")["details"]["broadened"]
            assert not ollama.calls and not ollama.tags
            assert page.locator('.msg.assistant').count()==2
            page.get_by_role('button',name='Review options').click()
            dialog.wait_for()
            assert choose("Yes, use Ollama")['general_knowledge']
            page.get_by_text(REPLY,exact=True).first.wait_for()
            assert not page.locator('.ollama-notice').count()
            assert MODEL not in page.locator(".thread").inner_text()

            assert fallback_calls()==1 and REPLY in page.locator('.answer').last.inner_text()
            assert page.locator('.msg.assistant').count()==2
            assert page.locator('.source-pill').count()==0
            ask('What is the capital of France?')
            dialog.wait_for()
            assert choose("Escape")["abstained"] and fallback_calls()==1
            assert ask('What is the ratio?')['details']['route']=='clarify'
            assert not dialog.is_visible()
            assert ask('What is Atlas?')['citations']
            page.locator('.sources-row').first.wait_for()
            assert not dialog.is_visible()
            assert not ask('According to the PDF, what is the capital of Japan?')['details'].get('ollama_offer')
            assert not dialog.is_visible()
            switch.click()
            assert not ask(QUESTION)['details'].get('ollama_offer')
            assert not dialog.is_visible() and fallback_calls()==1
            # Simulate a previously saved V11 turn, which kept its answer label in the stored body.
            def old_turn(route):
                response = route.fetch()
                data=response.json()
                for msg in data["messages"]:
                    payload=msg["payload"] or {}
                    if payload.get("general_knowledge"):
                        payload["details"]["answer_label"]="Legacy notice"
                        msg["content"]="Legacy notice\n\n"+msg["content"]
                route.fulfill(response=response,json=data)
            page.route("**/api/conversations/*",old_turn)
            page.reload()
            assert switch.get_attribute('aria-checked')=='false'
            page.locator('.history-item').first.click()
            page.get_by_text(REPLY,exact=True).first.wait_for()
            assert not page.locator('.ollama-notice').count()
            assert MODEL not in page.locator(".thread").inner_text()

            assert not dialog.is_visible() and fallback_calls()==1
            assert "Legacy notice" not in page.locator("body").inner_text()
            page.unroute("**/api/conversations/*")
            switch.click()
            page.set_viewport_size({'width':390,'height':815})
            page.locator('nav.sidebar').wait_for(state='hidden')
            page.get_by_label("Dark mode").click()
            ask(QUESTION)
            dialog.wait_for()
            assert dialog.is_visible()
            assert dialog.evaluate('node => node.scrollWidth<=node.clientWidth')
            assert page.evaluate('document.body.scrollWidth<=innerWidth')
            ollama.status=503
            assert choose("Yes, use Ollama")["details"]["ollama_fallback_error"]=='unavailable'
            page.locator('.ollama-failure').last.wait_for()
            assert fallback_calls()==2
            assert not dialog.is_visible()
            page.get_by_role('button',name='Review options').click()
            assert choose('Cancel')['abstained'] and fallback_calls()==2
            assert not errors,errors
            print('PASS first turn, question-specific prompt, all three choices, scope, ESC, refusal, retries, saved history, mobile + desktop')
            page.set_viewport_size({"width":1350,"height":820})
            page.get_by_role('button',name='New chat', exact=True).click()
            assert ask("What is Atlas?")["citations"]
            page.get_by_label('Copy answer').last.wait_for()
            page.get_by_label("Light mode").click()
            page.get_by_label('Save context',exact=True).last.click()
            page.get_by_label('Remove saved context').wait_for()
            page.get_by_label('Saved context',exact=True).click()
            page.locator(".memory-pick").first.click()
            page.locator(".selected-context").wait_for()
            page.locator(".selected-context .link").click()
            page.get_by_label("Answer mode").click()
            page.get_by_role("button",name="Calculator").first.click()
            assert '25' in ask('(1000 - 800) / 800 * 100')['answer']
            page.get_by_label("Answer mode").click()
            page.get_by_role("button",name="Deep search").first.click()
            assert ask("What is Atlas?")["citations"]
            page.get_by_role('button',name='New chat',exact=True).click()
            page.get_by_role('button',name='Documents 2',exact=True).click()
            page.locator(".docs").wait_for()
            page.get_by_role('button',name='Research results').click()
            page.locator('table.results').first.wait_for()
            page.keyboard.press("Control+k")
            page.get_by_label("Search chat titles").fill("Atlas")
            page.locator(".history-more").first.click()
            page.get_by_label("Chat title",exact=True).fill("Station overview")
            page.get_by_role("button",name="Save",exact=True).click()
            page.get_by_role("dialog").wait_for(state="hidden")
            page.get_by_label("Search chat titles").fill("Station overview")
            page.get_by_role("button",name="Station overview",exact=True).click()
            page.locator(".source-pill").first.wait_for()
            page.get_by_role("button",name="Close sidebar").click()
            page.get_by_role("button",name="Open sidebar").click()
            page.locator(".history-more").first.click()
            page.get_by_role("button",name="Delete",exact=True).click()
            page.get_by_role("button",name="Delete chat",exact=True).click()
            page.get_by_role("dialog").wait_for(state="hidden")
            page.get_by_label("Manage chat Station overview").wait_for(state="detached")
            print('PASS navigation, saved context, calculator, deep search, evaluation, search, rename and delete')
            assert not errors, errors
            # A fresh library and the quick actions, with the two example PDFs.
            with httpx.Client(base_url=url,trust_env=False,timeout=120) as c:
                for d in c.get('/api/documents').json()['documents']:
                    assert c.delete("/api/documents/"+d["id"]).is_success
            page.reload()
            page.get_by_role('button',name="Upload files",exact=True).wait_for()
            page.locator("input[type=file]").set_input_files([str(next(Path("../test-files").glob("100*.pdf")).resolve()),str(Path("../test-files/python-demo.pdf").resolve())])
            page.locator('.scope-btn[data-ready="2"]').wait_for(timeout=120000)
            for button,route in [("Summarize","summary"),("Compare files","comparison"),("Main topics","document_overview"),("Find formulas","formula_lookup")]:
                page.get_by_role("button",name=button,exact=True).click()
                with page.expect_response("**/api/chat",timeout=20000) as response:
                    page.get_by_label("Send",exact=True).click()
                payload=response.value.json()
                print(button,payload["details"]["route"],len(payload["citations"]))
                assert payload["details"]["route"]==route and len(payload["citations"])>=1,payload["answer"][:200]
                page.get_by_role("button",name="New chat",exact=True).click()
            page.set_viewport_size({"width":360,"height":700})
            page.locator("nav.sidebar").wait_for(state="hidden")
            page.get_by_label("Choose documents").click()
            page.get_by_label("python-demo.pdf").check()
            page.get_by_label("Choose documents").click()
            assert "Python" in ask("What is Python?")["answer"]
            page.locator('button.cite').first.click()
            page.locator(".source-body mark").first.wait_for()
            assert page.evaluate("document.body.scrollWidth<=innerWidth")
            page.get_by_label('Close source').click()
            page.get_by_label('Open sidebar').click()
            page.get_by_role('button',name="New chat",exact=True).click()
            assert not page.locator("nav.sidebar").is_visible()
            assert not errors,errors
            print("PASS old reply compatibility, both uploaded PDFs, quick actions, mobile sources and sidebar")
            b.close()
        server.should_exit=True
        t.join(4)


if __name__ == "__main__":
    run()
