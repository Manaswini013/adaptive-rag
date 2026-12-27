import { useEffect, useRef, useState } from "react";
import { ACCEPT, FORMATS_HINT, api } from "../api.js";
import Message from "./Message.jsx";
import { Recall } from "./Recall.jsx";
import FallbackDialog from "./FallbackDialog.jsx";
import SourcePanel from "./SourcePanel.jsx";

import {Icon, Ribbon} from "./Art.jsx";

const MODES = {
  documents: ["Document chat", "Ask questions and check the sources", "book"],
  research: ["Deep search", "Research up to five questions at once", "search"],
  calculator: ["Calculator", "Evaluate a numerical expression", "calc"]
};
const PROMPTS = {
  documents: [
    ["file","Summarize","Summarize the documents"],
    ["compare","Compare files","Compare the documents"],
    ["idea","Main topics","What are the main topics?"],
    ["math","Find formulas","Show me mathematical formulas"]
  ],
  research: [
    ["file","Overview","Summarize the document\nWhat examples does it give?"],
    ["idea","Key figures","What are the key numbers and figures?\nWhat are the key dates?"]
  ],
  calculator: [
    ["math","Profit %","(1000 - 800) / 800 * 100"],
    ["calc","Repeated dilution","1000 * (1 - 100/1000)^5"],
    ["plus","Square root","sqrt(225)"]
  ]
};

const progressText = (d) => {
  const p = d.progress;
  if (!p) return d.status === "pending" ? "waiting" : "starting";
  const label = { ocr: "reading scanned page", embedding: "embedding", sheets: "reading sheet", slides: "reading slide", reading: "reading" }[p.stage] || p.stage;
  return p.total ? `${label} ${p.current}/${p.total}` : label;
};

export default function Chat({ conversationId, documents, header, ollamaModel, useOllama, onConversationCreated, onUploaded }) {
  const [pending, setPending] = useState(null);
  const [choosing, setChoosing] = useState(false);
  const choiceLock = useRef(false);
  const createdHere = useRef(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [source, setSource] = useState(null);
  const [notice, setNotice] = useState("");
  const [scope, setScope] = useState([]);          // selected document ids; empty = all documents
  const [scopeOpen, setScopeOpen] = useState(false);
  const [mode, setMode] = useState("documents");
  const [showMemory, setShowMemory] = useState(false);
  const [context, setContext] = useState(null);
  const [modeOpen, setModeOpen] = useState(false);
  const [loading, setLoading] = useState(!!conversationId);
  const [dragging, setDragging] = useState(false);
  const modeBox = useRef(null);
  const scopeBox = useRef(null);
  const dragDepth = useRef(0);
  useEffect(()=>{
    const out=e=>{
      if(!modeBox.current?.contains(e.target)) setModeOpen(false);
      if(!scopeBox.current?.contains(e.target)) setScopeOpen(false);
    };
    const escape=e=>{ if(e.key==="Escape"){setScopeOpen(false);setModeOpen(false);} };
    window.addEventListener("pointerdown",out);
    window.addEventListener("focusin",out);
    window.addEventListener("keydown",escape);
    return ()=>{window.removeEventListener("pointerdown",out);window.removeEventListener("focusin",out);window.removeEventListener("keydown",escape);};
  },[]);
  function selectMode(id) {
    setMode(id);setModeOpen(false);setContext(null);setScopeOpen(false);setError("");setNotice("");
    requestAnimationFrame(()=>taRef.current?.focus());
  }
  function draft(text) {
    setInput(text);taRef.current?.focus();
  }
  const convId = useRef(conversationId);
  const updateMessage = (id, data) => {
    setMessages(list => list.map(m => m.message_id === id ? { ...m, ...data } : m));
    if (data.saved === false && context?.message_id === id) setContext(null);
  };
  const abortRef = useRef(null);
  const endRef = useRef(null);
  const fileRef = useRef(null);
  const taRef = useRef(null);

  useEffect(() => {
    if (!conversationId || conversationId === createdHere.current) return;
    let live = true;
    api.conversation(conversationId).then(({messages: stored}) => {
      if (!live) return;
      const thread = stored.map((m, i) => ({
        role: m.role, content: m.content,
        question: m.role === "assistant" ? stored[i-1]?.content : undefined,
        ...(m.payload || {}),
      }));
      setMessages(thread);
      const last = [...thread].reverse().find(m => m.role === "assistant");
      if (last?.document_ids) setScope(last.document_ids);
    }).catch((e) => { if (live) setError(e.message); }).finally(()=>{if(live)setLoading(false);});
    return () => { live = false; };
  }, [conversationId]);

  const ready = documents.filter((d) => d.status === "indexed" || d.status === "partial");
  const working = documents.filter((d) => d.status === "pending" || d.status === "indexing");
  const hint = {
    research: "Enter up to five questions, one per line.",
    calculator: "Use numbers, +, −, *, /, ^, parentheses or sqrt()."
  }[mode];
  const localFallback = !!ollamaModel && useOllama && !context && mode === "documents";
  const unavailable = mode !== "calculator" && scope.some(id => !ready.some(d => d.id === id));

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [messages, busy]);

  useEffect(() => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 200) + "px";
  }, [input]);

  useEffect(() => () => abortRef.current?.abort(), []);

  async function chooseFallback(action) {
    if (choiceLock.current || !pending || busy) return;
    choiceLock.current = true;
    const { message_id, details } = pending;
    setPending(null);
    setChoosing(true);
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const res = await api.fallbackChoice(message_id, {
        conversation_id: convId.current, offer_id: details.ollama_offer.id, action,
      });
      updateMessage(message_id, { ...res, content: res.answer });
      setNotice(action === "search_again" && res.abstained
        ? "The wider search found no answer. You can review the options again below the message."
        : "");
    } catch (e) {
      setNotice("");
      setError(e.message);
    } finally {
      setBusy(false);
      setChoosing(false);
      choiceLock.current = false;
      taRef.current?.focus();
    }
  }

  async function send(text, opts = {}) {
    const message = (text ?? input).trim();
    if (!message || busy || pending || loading) return;
    const selectedMode = opts.mode || mode;
    const selectedScope = opts.scope || scope;
    const memory = !opts.mode && selectedMode === "documents" ? context : null;
    if (selectedMode !== "calculator" && selectedScope.some(id=>!ready.some(d=>d.id===id))) {
      setError("A selected document is unavailable. Update the document selection.");
      return;
    }
    setError(""); setInput(""); setBusy(true); setNotice(""); setScopeOpen(false);
    setMessages((m) => [...m, { role: "user", content: message, mode: opts.mode }]);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      const res = await api.chat({ message, conversation_id: convId.current, mode: selectedMode, broaden: !!opts.broaden,
        allow_ollama_fallback: localFallback && selectedMode === "documents" && !opts.broaden,
        ...(selectedMode !== "calculator" && selectedScope.length ? { document_ids: selectedScope } : {}),
        ...(memory ? { context_id: memory.message_id } : {}),
      }, ctrl.signal);
      if (memory) setContext(null);
      if (!convId.current) {
        convId.current = createdHere.current = res.conversation_id;
        onConversationCreated(res.conversation_id);
      }
      const reply = { role: "assistant", content: res.answer, ...res, question: message,
        document_ids: selectedScope };
      setMessages(m => [...m, reply]);
      if (localFallback && res.details?.ollama_offer) setPending(reply);
    } catch (e) {
      if (e.name === "AbortError") setMessages((m) => [...m, { role: "assistant", content: "Stopped.", stopped: true }]);
      else {
        setError(e.message);
        setMessages(m=>m.slice(0,-1));
        setInput(current=>current||message);
      }
    } finally {
      setBusy(false); abortRef.current = null;
    }
  }

  async function upload(files) {
    if (!files?.length) return;
    setNotice("Uploading…");
    setError("");
    try {
      const r = await api.upload(files);
      const ok = r.results.filter((x) => x.ok);
      const failed = r.results.filter((x) => !x.ok);
      setNotice([
        ok.length ? `Added ${ok.map((x) => x.document.filename + (x.duplicate ? " (already uploaded)" : "")).join(", ")}. ` : "",
        failed.length ? `Not added: ${failed.map((x) => `${x.filename}: ${x.error}`).join("; ")}` : "",
      ].filter(Boolean).join(" "));
      await onUploaded();
      if(ok.length && mode==="calculator") selectMode("documents");
    } catch (e) { setNotice(e.message); }
  }

  const onKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(); }
  };

  const home=!loading && messages.length===0;
  const picker=<div className="mode-picker" ref={modeBox}>
    <button className="mode-btn" disabled={busy} aria-label="Answer mode" aria-expanded={modeOpen}
      onClick={()=>setModeOpen(!modeOpen)}>{MODES[mode][0]}<Icon name="down" size={16}/></button>
    {modeOpen && <div className="popover mode-pop" role="group" aria-label="Choose answer mode">
      {Object.entries(MODES).map(([id,[title,description,icon]])=>
        <button key={id} onClick={()=>selectMode(id)} aria-pressed={mode===id}>
          <Icon name={icon} size={20}/><span>{title}<small>{description}</small></span>{id===mode && <Icon name="check" size={16}/>}
        </button>)}
    </div>}
  </div>;
  const selected = ready.filter(d=>!scope.length || scope.includes(d.id));
  const imageOnly = selected.length===1 && /\.(png|jpe?g|tiff?|webp|bmp)$/i.test(selected[0].filename);
  const prompts = mode==="documents" && imageOnly ? [
    ["file","Read text","What text is in the image?"],
    ["idea","Describe image","What is the image about?"]
  ] : PROMPTS[mode].filter(([icon])=>icon!=="compare" || selected.length>=2);
  const uploadButton=()=>fileRef.current?.click();
  const scopeLabel=scope.length===1 && !unavailable ? ready.find(d=>d.id===scope[0])?.filename :
    scope.length ? scope.length+" selected" : "All documents";
  return <>
    {header(picker,mode==="documents" && <button className="saved-btn" aria-label="Saved context" title="Saved context" disabled={busy||loading}
      onClick={()=>setShowMemory(true)}><Icon name="bookmark" size={18}/><span>Saved context</span></button>)}
    <div className={`chat-layout ${home?"welcome":"reading"}`}
      onDragEnter={e=>{if(e.dataTransfer.types.includes("Files")){e.preventDefault();dragDepth.current++;setDragging(true);}}}
      onDragOver={e=>e.preventDefault()}
      onDragLeave={()=>{dragDepth.current=Math.max(0,dragDepth.current-1);if(!dragDepth.current)setDragging(false);}}
      onDrop={e=>{e.preventDefault();dragDepth.current=0;setDragging(false);upload(e.dataTransfer.files);}}>
      {dragging && <div className="drop-overlay"><Icon name="upload" size={28}/>Drop to add documents</div>}
      {pending && <FallbackDialog question={pending.question} onChoose={chooseFallback} />}
      {home ? <div className="intro">
        <Ribbon/>
        <h1>{mode==="calculator"?"What shall we calculate?":mode==="research"?"What should we explore?":context?"Ask a follow-up":"What would you like to know?"}</h1>
        {hint && <p>{hint}</p>}
      </div> :
      <div className="chat-scroll">
        {loading ? <p className="loading">Opening chat…</p> :
          <div className="thread">
            {messages.map((m, i) => choosing && i===messages.length-1 ? null : (
              <Message key={i} message={m} onCite={setSource}
                change={updateMessage} notify={setNotice} busy={busy}
                onResolve={id => {
                  setScope([id]); setContext(null); setMode("documents");
                  send(m.question, { scope: [id], mode: "documents" });
                }}
                onOffer={localFallback && i === messages.length - 1 && m.details?.ollama_offer
                  && JSON.stringify([...(m.document_ids || [])].sort()) === JSON.stringify([...scope].sort())
                  ? () => setPending(m) : null}
                onBroaden={() => send(m.question, { mode: "documents", broaden: true })}
                />
            ))}
            {busy && <div className="msg assistant"><div className="typing" role="status" aria-label="Working"><span /><span /><span /></div></div>}
            <div ref={endRef} />
          </div>}
      </div>}

      <div className="composer-wrap">
        {error && <div className="banner error" role="alert">{error}</div>}
        {notice && <div className="banner" role="status" onClick={() => setNotice("")}>{notice}</div>}
        {working.length > 0 && (
          <div className="banner" role="status">
            Indexing {working.map((d) => `${d.filename} (${progressText(d)})`).join(", ")}…
          </div>
        )}
        {unavailable && <div className="banner" role="status">A selected document is unavailable. <button className="link" onClick={() => setScope([])}>Use all available documents</button></div>}
        {showMemory && <Recall scope={scope} close={() => setShowMemory(false)} onChange={updateMessage}
          onReset={() => { setMessages(ms => ms.map(m => ({...m, vote:null}))); setNotice("All retrieval ratings cleared."); }}
          attach={item => { setContext(item); setShowMemory(false); setNotice(""); taRef.current?.focus(); }} />}
        {context && <div className="selected-context"><span><strong>Follow up locally</strong> · {context.question}</span>
          <button className="link" onClick={() => setContext(null)}>Remove</button></div>}
        <div className="composer">
          <textarea ref={taRef} rows={1} maxLength={4000} value={input} disabled={loading}
            placeholder={({calculator:"Enter an expression",research:"Ask up to five questions…"})[mode] ||
              (context?"Ask a follow-up or type ‘again’":ready.length?"Ask about your documents…":"Ask a question or add a document…")}
            onChange={e=>setInput(e.target.value)} onKeyDown={onKeyDown} aria-label="Message"/>
          <div className="composer-actions" ref={scopeBox}>
            <input ref={fileRef} type="file" multiple accept={ACCEPT} hidden onChange={e=>{upload(e.target.files);e.target.value="";}}/>
            {mode!=="calculator" && <>
              <button className="icon-btn attach" onClick={uploadButton} aria-label="Attach documents" title={`Attach ${FORMATS_HINT}`}><Icon name="plus" size={22}/></button>
              <button className="scope-btn" data-ready={ready.length} disabled={busy||loading||!!context} aria-label="Choose documents" aria-expanded={scopeOpen}
                onClick={()=>setScopeOpen(o=>!o)} title={context?"Using saved sources":scopeLabel}>
                <Icon name="stack" size={17}/><span>{context?"Saved sources":scopeLabel}</span><Icon name="down" size={14}/>
              </button>
              {scopeOpen && <div className="popover scope-pop" role="group" aria-label="Choose which documents to search">
                <button onClick={()=>{setScope([]);setScopeOpen(false);}}><Icon name="stack" size={17}/>All documents ({ready.length}){!scope.length && <Icon name="check" size={16}/>}</button>
                {ready.map(d=><label key={d.id} className="scope-item">
                  <input type="checkbox" checked={scope.includes(d.id)}
                    onChange={e=>{const on=e.target.checked; setScope(sc=>on?[...sc,d.id]:sc.filter(x=>x!==d.id));}}/>
                  <span title={d.filename}>{d.filename}</span></label>)}
                <button onClick={()=>{setScopeOpen(false);uploadButton();}}><Icon name="plus" size={17}/>Add documents</button>
              </div>}
            </>}
            {mode==="calculator" && <span className="calc-syntax"><Icon name="calc" size={16}/> + &nbsp; − &nbsp; × &nbsp; ÷ &nbsp; ^ &nbsp; sqrt()</span>}
            {choosing ? <button className="send" disabled aria-label="Updating answer"><Icon name="more"/></button>
              : busy ? <button className="send" onClick={()=>abortRef.current?.abort()} aria-label="Stop"><span className="stop"/></button>
              : <button className="send" onClick={()=>send()} disabled={!input.trim()||loading} aria-label="Send"><Icon name="send" size={21}/></button>}
          </div>
        </div>
        {home && !context && <div className="examples" style={{visibility:input?"hidden":"visible"}}>
          {mode==="documents" && !ready.length ? <>
            <button onClick={uploadButton}><Icon name="upload"/>Upload files</button>
            <button onClick={()=>selectMode("research")}><Icon name="search"/>Deep search</button>
            <button onClick={()=>selectMode("calculator")}><Icon name="calc"/>Calculator</button>
          </> : prompts.map(([icon,label,text])=><button key={label} onClick={()=>draft(label==="Summarize" && selected.length===1 ? "Summarize the document" : text)}>
            <Icon name={icon} size={17}/>{label}</button>)}
        </div>}
        {!home && hint && <p className="composer-hint">{hint}</p>}
      </div>
      <SourcePanel citation={source} onClose={()=>setSource(null)} />
    </div>
  </>;
}
