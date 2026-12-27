<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>Adaptive RAG v12 · Test guide</title>
<style>
*{box-sizing:border-box}
:root{--ink:#142f37;--dim:#4d6670;--bg:#f3f6f6;--line:#d9e2e2;--blue:#205269;--teal:#09695d;--green:#dbf2eb;--warm:#fff1d6;--orange:#874305}
body{background:var(--bg);color:var(--ink);margin:0;font:15px/1.55 "Segoe UI",system-ui,sans-serif}
header{background:#102f39;color:white}
.wrap{width:min(1060px,94%);margin:auto}
header .wrap{padding-top:24px}
.brand,.row,.flex,nav,.tools,.actions,.scores,.progress,.headline{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.brand,.row,.progress,.headline{justify-content:space-between}
.brand{font-size:11px;letter-spacing:1.8px;font-weight:700;color:#bcdfdc}
.brand span{display:flex;gap:10px;align-items:center}
.logo{display:block;width:22px;height:22px}
h1{font-size:clamp(27px,3.8vw,39px);line-height:1.2;letter-spacing:-1.3px;margin:20px 0 6px;font-weight:650}
h2{font-size:21px;margin:0 0 6px;line-height:1.35;letter-spacing:-.4px}
h3{font-size:16px;margin:0;line-height:1.35}
p{margin:6px 0 10px}strong{font-weight:650}
header p{color:#d0e3e6;font-size:15px;margin-bottom:19px}
nav{gap:25px}
button,input,select,textarea{font:inherit;color:inherit;border:1px solid #c7d6d8;background:#fff;border-radius:7px;padding:8px 12px}
button,select,summary{cursor:pointer}
button{font-size:14px;font-weight:600;transition:.12s}
button:hover{background:#ecf6f4;border-color:#80bdb5}
button:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible,textarea:focus-visible{outline:3px solid #dc964a;outline-offset:2px}
nav button,nav button:hover{background:transparent;color:#c7d9dc;border:0;border-radius:0;padding:12px 0;border-bottom:3px solid transparent}
nav button[aria-selected=true]{color:#fff;border-bottom-color:#76e0bd}
main{padding:22px 0 48px}
section,article,.stat{background:#fff;border:1px solid var(--line);border-radius:12px;margin:0 0 12px;padding:20px 23px}
section.intro{border-left:4px solid #269a80}
.dim,.setup,.small{color:var(--dim)}
.small,.setup{font-size:13.5px}
.eyebrow{font-size:11px;letter-spacing:1.1px;text-transform:uppercase;font-weight:700;color:var(--teal)}
.step,.state,.pill,.tag{display:inline-block;font-weight:650;border-radius:5px;font-size:12px;padding:3px 8px;line-height:1.5}
.step{font-family:Consolas,monospace;color:var(--blue);background:#e9f1f4;font-size:13px}
.tag{color:var(--blue);background:#eef4f8}
.state,.pill{color:var(--teal);background:var(--green)}
.pill{color:#afebd9;background:#214752;text-transform:none;letter-spacing:0}
.bad{color:#9f3428;background:#ffebe7}
.warn{color:var(--orange);background:var(--warm)}
.plain{background:#eff3f4;color:var(--dim)}
.actions button{padding:5px 12px;min-width:55px}
.actions button[aria-pressed=true]{background:#185262;color:white;border-color:#185262}
.controls{padding:12px 0 4px}
.tools>*{font-size:14px;max-width:100%;min-height:42px}
.tools input{flex:1 1 230px;min-width:140px}
.tools select{flex:0 1 auto}
.blank{padding:36px;text-align:center}
a{color:var(--teal)}
.bar{height:7px;background:#e4eeed;border-radius:20px;overflow:hidden;margin-top:8px}
.bar i{display:block;height:100%;background:#1f927d;border-radius:20px}
.progress{margin:16px 0 6px}
.question{background:#f3f7f8;border:1px solid #e2eaec;border-radius:8px;display:flex;gap:12px;justify-content:space-between;align-items:center;padding:13px 15px;margin:12px 0}
.question p{font-size:16px;white-space:pre-wrap;margin:0;line-height:1.5;font-weight:550}
.question button,.primary{background:var(--teal);color:#fff;border-color:var(--teal);flex:none}
.question button:hover,.primary:hover{background:#0f534d;color:#fff}
.copy{min-width:74px}
.setup{margin-top:9px}
.expected{margin:12px 0 0}
details{margin-top:12px}
summary{font-size:14px;font-weight:600;color:var(--teal)}
details>div,.evidence{padding:12px 15px;border-radius:8px;background:#f6f8f8;margin:10px 0;white-space:pre-wrap;overflow-wrap:anywhere}
ol{margin:7px 0 0;padding-left:22px}
li{margin-bottom:5px}
code,.mono{font:13px/1.55 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
code{background:#edf3f3;border-radius:3px;padding:2px 4px}
textarea{width:100%;min-height:64px;resize:vertical;margin-top:8px;font-size:14px}
footer{padding:22px 0;color:var(--dim);font-size:13px}
.scores{align-items:stretch;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:15px}
.stat{margin:0;padding:16px 19px}
.stat b{font-weight:650;font-size:28px;letter-spacing:-1px;display:block}
.stat span{font-size:13px;color:var(--dim)}
.testrow{display:grid;grid-template-columns:1fr 1.6fr auto;align-items:center;gap:12px;padding:12px 0;border-top:1px solid var(--line)}
.wide{overflow:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
td,th{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}
td:first-child,th:first-child{padding-left:0}
.labels{margin:12px 0 4px}
.hint{font-size:13px;color:#e6f2ef}
[hidden]{display:none!important}
#msg{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);padding:10px 18px;background:#153b45;color:white;border-radius:8px}
#msg:empty{display:none}
@media(max-width:720px){
body{font-size:14px}.wrap{width:93%}header .wrap{padding-top:16px}
nav{gap:16px}nav button{font-size:13px}main{padding:14px 0}
section,article,.stat{padding:15px}.stat b{font-size:23px}
.question{align-items:flex-start;flex-direction:column;gap:8px;padding:12px}
.question p{font-size:15px}.question button{padding:5px 10px}
.scores{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.tools select{flex:1 1 128px;min-width:0}.tools input{flex:1 1 100%}.tools{gap:7px}
.testrow{grid-template-columns:1fr auto;gap:4px}.testrow .small{grid-column:1/-1;grid-row:2}
.brand{font-size:10px;letter-spacing:1px;gap:5px}.brand span{gap:5px}.pill{font-size:11px}
}
.pair{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px}
.pair>div{min-width:0;white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:720px){.pair{grid-template-columns:minmax(0,1fr)}}
</style></head>
<body>
<header><div class="wrap">
<div class="brand"><span><svg class="logo" viewBox="0 0 24 24" aria-hidden="true"><path d="M2 5h11M2 11h7M2 17h7" stroke="#9de6d6" stroke-width="2.2" stroke-linecap="round"/><circle cx="16" cy="13" r="5" fill="none" stroke="white" stroke-width="2"/><path d="M19 17l4 5" stroke="white" stroke-width="2" stroke-linecap="round"/></svg> ADAPTIVE RAG &nbsp; / &nbsp; V12</span><div class="pill" id="source"></div></div>
<h1>Retrieval test guide</h1><p>Try a question, open the cited source and check whether it actually supports the answer.</p>
<nav aria-label="Test sections"><button data-page="manual">Try in chat</button><button data-page="rows">230 questions</button><button data-page="results">Run results</button></nav>
</div></header>
<main class="wrap">
<div id="intro"></div>
<div id="filters">
<div class="controls"><div class="tools">
<input type="search" id="search" aria-label="Search tests" placeholder="Search a question, test ID or topic">
<select id="group" aria-label="Filter by category"></select>
<select id="level" aria-label="Filter by difficulty"><option value="">All levels</option><option>Easy</option><option>Medium</option><option>Hard</option></select>
<select id="state" aria-label="Filter by outcome"></select><button id="clear">Clear</button>
</div></div>
<div class="progress"><span class="small" id="count"></span><button id="export">Export my checks</button></div>
</div>
<div id="list"></div>
<div id="paging" class="row"></div>
<footer>Adaptive RAG v12 &nbsp;·&nbsp; The guide works locally. Copy questions into the app yourself. Keep the test files, notes and report private.</footer>
</main><div id="msg" role="status"></div>
<script type="application/json" id="data">@@DATA@@</script>
<script>
const D=JSON.parse(document.getElementById("data").textContent), el=id=>document.getElementById(id);
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"<":"&lt;",">":"&gt;","&":"&amp;",'"':"&quot;","'":"&#39;"}[c]));
const idx=Object.fromEntries(D.rows.concat(D.manual).map(x=>[x.id,x])), key="v12-test-checks-"+(D.sample?"sample":D.info.created);
let page=D.sample?"manual":"results", status={}, pos=0, timer, size=12;
try{status=JSON.parse(localStorage.getItem(key)||"{}")||{}}catch{}
el("source").textContent=D.sample?"Guide + sample run":"Local test run";
function notify(msg){el("msg").textContent=msg;clearTimeout(timer);timer=setTimeout(()=>el("msg").textContent="",2900)}
function persist(){try{localStorage.setItem(key,JSON.stringify(status))}catch{notify("Use Export my checks to keep your results.")}}
function opts(id,title,options){el(id).innerHTML=[title,...options].map((x,i)=>'<option value="'+(i?esc(x):"")+'">'+esc(x)+'</option>').join("")}
const tag=(v,c="tag")=>'<span class="'+c+'">'+esc(v)+'</span>';
const line=t=>'<div class="small">'+t+'</div>';
const query=(id,q)=>q?'<div class="question"><p>'+esc(q)+'</p><button data-copy="'+id+'" class="copy">Copy</button></div>':"";
const stateTag=s=>tag(s,"state "+(["Missed","Check refusal","Fail"].includes(s)?"bad":["Partial","Review choice","Skip"].includes(s)?"warn":s==="No run"?"plain":""));
function header(){
if(page==="manual"){
return '<section class="intro"><h2>Start with the ratio test</h2><ol><li>Extract the combined ZIP. Turn off Ollama fallback for retrieval-only checks. Open your <strong>v12 project</strong> in VS Code. Run <code>.\\start-app.bat</code> in PowerShell.</li><li>In Documents, upload the aptitude PDF from <strong>test-files</strong>. Wait for indexing. You can add the other PDFs, text files and WEBP for later checks. Leave the JSONL file out of the chat.</li><li>Choose the file under <strong>All documents</strong>. Copy the first question. Check the result, then try the follow-up in that same chat.</li></ol><details><summary>How do I run everything automatically?</summary><div>After the first launch, stop the app with Ctrl+C. In the same folder as start-app.bat, double-click RUN-TESTS.bat. The launcher checks development dependencies, tests a temporary copy of the local backend and opens a new report. The seven suites use local inference and simulated providers. Open Run results to see the scope of the checks.</div></details><p class="small">Each check starts in a new chat unless instructed otherwise. The last four checks cover Ollama and the chat interface.</p><div id="progress"></div></section>';
}
if(page==="rows")return '<section class="intro"><h2>Question bank · 17 categories</h2><p>Use Documents with only the aptitude PDF and the poster selected. Start fresh for each question. For follow-ups, run the listed earlier questions first in the same chat.</p><p class="small">The badges show '+(D.sample?"the included Linux sample":"your local run")+'. “All cited” measures coverage, even if extra passages were cited. Open a result to inspect the five hybrid hits, final citations and actual answer. Score answer quality separately.</p><button data-focus="gaps">Show missing or partial citations</button></section>';
return results();
}
function updateProgress(){
if(page!=="manual")return;
const count=s=>D.manual.filter(r=>status[r.id]?.result===s).length;
const p=count("Pass"),f=count("Fail"),s=count("Skip"),t=D.manual.length;
el("progress").innerHTML='<div class="progress"><strong>'+(p+f+s)+' of '+t+' reviewed</strong>'+line(p+' passed &nbsp; · &nbsp; '+f+' failed &nbsp; · &nbsp; '+s+' skipped')+'</div><div class="bar"><i style="width:'+100*(p+f+s)/t+'%"></i></div>';
}
function selectPage(name){
page=name;pos=0;let manual=name==="manual",show=name!=="results";
document.querySelectorAll("[data-page]").forEach(b=>b.setAttribute("aria-selected",String(b.dataset.page===name)));
el("intro").innerHTML=header();el("filters").hidden=!show;el("list").innerHTML=el("paging").innerHTML="";
if(!show)return;
el("search").value=el("level").value="";el("level").hidden=manual;
let groups=[...new Set(D[page].map(t=>t.group))];if(!manual)groups.sort();
opts("group",manual?"All features":"All categories",groups);
opts("state",manual?"My ratings":"All outcomes",manual?["Unrated","Pass","Fail","Skip"]:["Citation gaps","Top 5 incomplete","First rank missed","Extra citations","Needs visual review","Unrated","Pass","Fail","Skip",...new Set(D.rows.map(r=>r.state))]);
updateProgress();render();
}
function match(r){
const val=el("state").value,g=el("group").value,q=el("search").value.trim().toLowerCase(),level=el("level").value;
if(g&&g!==r.group||level&&level!==r.level)return false;
if(q&&![r.id,r.title,r.q,r.setup,r.group,r.evidence,r.mode].join(" ").toLowerCase().includes(q))return false;
if(!val)return true;
if(["Pass","Fail","Skip","Unrated"].includes(val))return (status[r.id]?.result||"Unrated")===val;
if(val==="Citation gaps")return !!r.missing?.length;
if(val==="Extra citations")return !!r.extra?.length;
if(val==="Top 5 incomplete")return D.scored&&r.targets.length&&!r.full5;
if(val==="First rank missed")return D.scored&&r.first.length&&!r.top1;
if(val==="Needs visual review")return r.visual;
return val===r.state;
}
function actions(r){
return '<div class="row labels"><div class="actions"><span class="small">My check</span>'+["Pass","Fail","Skip"].map(v=>'<button data-rate="'+r.id+'" data-value="'+v+'" aria-pressed="'+(status[r.id]?.result===v)+'">'+v+'</button>').join("")+'</div><button data-note="'+r.id+'">'+(status[r.id]?.note?"View note":"Add note")+'</button></div><textarea id="note'+r.id+'" aria-label="Note for '+r.id+'" data-editor="'+r.id+'" placeholder="Record what was wrong, missing or poorly ranked." hidden>'+esc(status[r.id]?.note||"")+'</textarea>';
}
function box(r){
let s='<article id="'+r.id+'"><div class="row"><div class="flex">'+tag(r.id,"step")+'<h3>'+esc(r.title)+'</h3></div><div class="flex">'+tag(r.group,"tag plain")+(r.level?tag(r.level)+stateTag(r.state):tag(r.mode))+'</div></div>';
if(r.prior?.length)s+='<details open><summary>First send '+esc(r.prior.join(" → "))+' in order</summary>'+r.prior.map(id=>query(id,idx[id].q)).join("")+'</details>';
s+='<div class="setup">'+esc(r.setup)+(r.mode&&r.level?' &nbsp; · &nbsp; '+esc(r.mode):"")+(r.visual?' &nbsp; · &nbsp; Check the original visually':"")+'</div>'+query(r.id,r.q);
s+='<div class="expected"><span class="eyebrow">What to check</span><div>'+esc(r.want)+'</div></div>';
if(r.missing?.length){
s+='<div class="evidence pair"><div><span class="eyebrow">Expected evidence</span>\n'+esc(r.evidence)+'</div><div><span class="eyebrow">'+(D.sample?"Sample answer":"Your local answer")+'</span>\n'+esc(r.answer)+'</div></div>';
}
if(r.evidence){
s+='<details><summary>Expected passage and source text</summary><div>'+esc(r.evidence)+'</div>'+r.snippets.map(t=>'<div class="small"><strong>'+esc(t.key)+'</strong>\n'+esc(t.text)+'</div>').join("")+'</details>';
}
if(r.route){
let fields=[["Expected",r.targets],["Hybrid top 5",r.hybrid],["Cited",r.cited],["Missing",r.missing],["Extra",r.extra],["Cited pages",[...new Set(r.pages.filter(n=>n!=null))]]];
if(r.first.length)fields.push(["First rank targets",r.first]);
s+='<details><summary>Inspect '+(D.sample?"sample":"run")+' retrieval and answer</summary><div class="small">P = aptitude PDF · I = poster. The top five are a separate search without conversation history. The final answer can use context.\n\n'+fields.map(([k,v])=>'<strong>'+k+'</strong>  '+esc(v.join(" · ")||"—")).join("\n")+'\n\n<strong>Route</strong>  '+esc(r.route)+'\n<strong>Abstained</strong>  '+(r.abstained?"Yes":"No")+'</div><div>'+esc(r.answer)+'</div></details>';
}
return s+actions(r)+'</article>';
}
function render(){
const rows=D[page].filter(match);if(pos>=rows.length)pos=0;
el("count").textContent=rows.length?((pos+1)+"–"+Math.min(pos+size,rows.length)+" of "+rows.length+" checks"):"No matching checks";
el("list").innerHTML=rows.slice(pos,pos+size).map(box).join("")||'<section class="blank">No matches. Clear the filters to see all checks.</section>';
el("paging").innerHTML=rows.length>size?'<button data-move="-1" '+(pos?"":"disabled")+'>Previous</button><span class="small">Page '+(1+pos/size)+' of '+Math.ceil(rows.length/size)+'</span><button data-move="1" '+(pos+size<rows.length?"":"disabled")+'>Next</button>':"";
}

function results(){
let s='<section class="intro"><h2>'+(D.sample?"Sample run on the v9 release":"Your local test run")+'</h2><p>'+esc(D.info.system+' · Python '+D.info.python+' · '+D.info.created)+' · MiniLM</p><p class="small">A completed run can still miss passages. Start with the gaps, then inspect the first-ranked result, the cited passages and the final wording.</p>'+(D.scored?'<button class="primary" data-focus="gaps">Review citation gaps</button>':'<strong>Retrieval run incomplete. Check queries.log before comparing scores.</strong>')+'</section>';
if(D.scored){
let a=D.rows.filter(r=>r.targets.length),u=D.rows.filter(r=>r.mode==="Abstain"),c=D.rows.filter(r=>r.mode==="Clarify"),m=a.filter(r=>r.targets.length>1),rank=a.filter(r=>r.first.length),sum=(rs,f)=>rs.filter(f).length;
const stats=[
 ["All reference chunks cited",a,sum(a,r=>r.state==="All cited")],
 ["At least one reference cited",a,sum(a,r=>r.state!=="Missed")],
 ["Full coverage in hybrid top 5",a,sum(a,r=>r.full5)],
 ["Multi-chunk coverage in top 5",m,sum(m,r=>r.full5)],
 ["First-ranked target correct",rank,sum(rank,r=>r.top1)],
 ["Unsupported requests declined",u,sum(u,r=>r.state==="Declined")],
 ["Explicit clarifications",c,sum(c,r=>r.state==="Clarified")],
 ["Partial citations",a,sum(a,r=>r.state==="Partial")],
 ["No target citation",a,sum(a,r=>r.state==="Missed")]
];
s+='<div class="scores">'+stats.map(([label,rs,n])=>'<div class="stat"><b>'+n+' / '+rs.length+'</b><span>'+label+'</span></div>').join("")+'</div>';
const hits=a.reduce((x,r)=>x+r.cited.length-r.extra.length,0),all=a.reduce((x,r)=>x+r.cited.length,0);
s+='<section><h2>Read the evidence</h2><p>'+hits+' of '+all+' cited chunks matched labeled references. Other chunks may be useful or irrelevant. Open the original before judging.</p><p class="small">The hybrid top five use the current question alone. The final citations can use conversation history, neighboring passages and additional retrieval stages. A correct citation can still accompany a wrong answer. A reply offering multiple options can be reasonable even when the app did not explicitly request clarification.</p><div class="flex"><button data-focus="top1">Review first-rank misses</button><button data-focus="visual">Review visual questions</button></div></section>';
}
s+='<section><h2>Automated suites</h2><p class="small">The backend suite includes feature checks and a simulated local model. Live model quality and Windows installation need separate checks.'+(D.sample?' This reference run used 350 offline tests and seven additional localhost tests that passed separately. One native Windows credential test was skipped.':D.info.loopback?'':' Localhost launcher tests were excluded from this run.')+'</p>';
for(const x of D.info.stages){
s+='<div class="testrow"><strong>'+esc(x.title)+'</strong><div class="small">'+esc(x.summary)+' · '+x.seconds+'s'+(D.sample?'':' · <a href="'+esc(x.log)+'">Log</a>')+'</div>'+tag(x.ok?'Completed':'Check log',x.ok?'state':'state bad')+'</div>';
}
s+='</section>';
const bs=D.info.stages.find(x=>x.baselines)?.baselines;
if(bs)s+='<section><h2>Six methods on 35 synthetic questions</h2><p class="small">Separate development dataset. Accuracy uses the project’s answer checks. Recall measures evidence in the top five. Mean reciprocal rank rewards an earlier first match.</p><div class="wide"><table><thead><tr><th>Method</th><th>Accuracy</th><th>Recall @ 5</th><th>Mean reciprocal rank</th></tr></thead><tbody>'+bs.map(x=>'<tr><td>'+esc(x.baseline.replaceAll("_"," "))+'</td><td>'+(100*x.accuracy).toFixed(1)+'%</td><td>'+(100*x["recall@5"]).toFixed(1)+'%</td><td>'+x.mrr.toFixed(3)+'</td></tr>').join("")+'</tbody></table></div></section>';
return s;
}
function jump(){el("filters").scrollIntoView({block:"start"})}
async function copy(q){
try{await navigator.clipboard.writeText(q);notify("Question copied")}
catch{let field=document.createElement("textarea");field.value=q;document.body.append(field);field.select();let ok=false;try{ok=document.execCommand("copy")}catch{}field.remove();if(ok)notify("Question copied");else window.prompt("Copy this question",q)}
}
document.addEventListener("click",ev=>{
const b=ev.target.closest("button");if(!b)return;
const d=b.dataset;
if(d.page){selectPage(d.page);return}
if(d.copy){copy(idx[d.copy].q);return}
if(d.note){const t=el("note"+d.note);t.hidden=!t.hidden;if(!t.hidden)t.focus();return}
if(d.rate){
 const v=status[d.rate]??={};v.result=v.result===d.value?"":d.value;persist();
 b.parentElement.querySelectorAll("button").forEach(x=>x.setAttribute("aria-pressed",String(x.dataset.value===v.result)));
 updateProgress();if(["Unrated","Pass","Fail","Skip"].includes(el("state").value))render();return;
}
if(d.focus){selectPage("rows");el("state").value=({gaps:"Citation gaps",top1:"First rank missed",visual:"Needs visual review"})[d.focus];render();jump();return}
if(d.move){pos+=Number(d.move)*size;render();jump();return}
if(b.id==="clear"){selectPage(page);return}
if(b.id==="export"){
const selected=Object.values(idx).filter(r=>status[r.id]?.note||status[r.id]?.result);
if(!selected.length){notify("Add a rating or note first.");return}
let content=selected.map(r=>({id:r.id,category:r.group,question:r.q,expected:r.want,assessment:status[r.id].result||"Unrated",notes:status[r.id].note||""}));
let link=document.createElement("a");link.href=URL.createObjectURL(new Blob([JSON.stringify(content,null,2)],{type:"application/json"}));link.download="RAG-v12-my-checks.json";link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
});
document.addEventListener("input",ev=>{let id=ev.target.dataset.editor;if(id){(status[id]??={}).note=ev.target.value;persist()}});
["state","level","group","search"].forEach(id=>el(id).addEventListener(id==="search"?"input":"change",()=>{pos=0;render()}));
selectPage(page);
</script></body></html>
