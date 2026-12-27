import {Icon} from "./Art.jsx";
import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";

export function Recall({ scope, close, attach, onChange, onReset }) {
  const dialog = useRef(null);
  const [query, setQuery] = useState("");
  const [items, setItems] = useState(null);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    const el = dialog.current;
    el.showModal();
    return () => el.close();
  }, []);
  useEffect(() => {
    let live = true;
    const timer = setTimeout(() => {
      api.searchMemory(query, scope).then(r => {
        if (live) setItems(r.items);
      }).catch(e => { if (live) setError(e.message); });
    }, query ? 220 : 0);
    return () => { live = false; clearTimeout(timer); };
  }, [query, scope, refresh]);

  async function remove(id) {
    try {
      await api.saveContext(id, false);
      onChange(id, { saved: false });
      setRefresh(x => x + 1);
    } catch (e) { setError(e.message); }
  }
  async function reset() {
    if (!window.confirm("Clear all retrieval ratings on this computer? Your saved questions and chats will stay.")) return;
    try {
      await api.clearRatings();
      onReset();
      close();
    } catch (e) { setError(e.message); }
  }
  return (
    <dialog className="memory-dialog" ref={dialog} onCancel={close} aria-labelledby="recall-title">
      <div className="memory-heading">
        <h2 id="recall-title">Saved context</h2>
        <button aria-label="Close saved context" className="icon-btn" onClick={close}>×</button>
      </div>
      <p>Find a question from any chat. Choose one to follow up using its original sources. Only files in your current selection appear.</p>
      <input autoFocus type="search" placeholder="Search by topic or meaning" aria-label="Search saved context" maxLength={500}
        value={query} onChange={e => setQuery(e.target.value)} />
      {error && <p role="alert">{error}</p>}
      <div className="memory-results">
        {items === null ? <p>Loading…</p> : items.length === 0 ?
          <p>{query ? "No matching saved questions." : "Click the bookmark under a cited answer to save it here."}</p> :
          items.map(item => <div className="memory-result" key={item.message_id}>
            <button className="memory-pick" onClick={() => attach(item)}>
              <strong>{item.question}</strong><span>{item.sources.join(" · ")}</span>
            </button>
            <button className="link" onClick={() => remove(item.message_id)}>Remove</button>
          </div>)}
      </div>
      <div className="memory-footer">Your ratings influence similar local searches. <button className="link" onClick={reset}>Clear all ratings</button></div>
    </dialog>
  );
}

export function ResponseActions({ message, change, notify, onResolve, busy }) {
  const [updating, setUpdating] = useState(false);
  const id = message.message_id;
  const d = message.details;
  if (message.general_knowledge || !id || d?.mode !== "documents" || d.route === "clarify") return null;
  if (d.route === "source_conflict") {
    return <div className="answer-actions">{[...new Map(message.citations.map(c => [c.document_id, c])).values()].map(c =>
      <button key={c.document_id} disabled={busy} onClick={() => onResolve(c.document_id)}>Use {c.filename}</button>)}</div>;
  }
  async function act(what) {
    if (updating) return;
    setUpdating(true);
    try {
      if (what === "save") {
        const r = await api.saveContext(id, !message.saved);
        change(id, r);
        notify(r.saved ? "Saved locally. Choose Saved context in another chat to continue." : "Saved context removed.");
      } else {
        const vote = what === message.vote ? "clear" : what;
        await api.rate(id, vote);
        change(id, { vote: vote === "clear" ? null : vote });
        notify(vote === "clear" ? "Rating removed." : "Rating saved locally for similar searches.");
      }
    } catch (e) { notify(e.message); }
    finally { setUpdating(false); }
  }
  return (
    <div className="answer-actions">
      {!!message.citations?.length && !message.abstained &&
        <button className="icon-btn" title={message.saved?"Remove saved context":"Save context"} aria-label={message.saved?"Remove saved context":"Save context"} disabled={updating} aria-pressed={!!message.saved} onClick={() => act("save")}>
          <Icon name="bookmark" size={16} fill={message.saved?"currentColor":"none"}/>
        </button>}
      {d.index_version && <>
        {!message.abstained && <button className="icon-btn" title="Helpful" aria-label="Helpful" disabled={updating} aria-pressed={message.vote === "helpful"} onClick={() => act("helpful")}><Icon name="up" size={16}/></button>}
        <button className="icon-btn" title="Missed evidence" aria-label="Missed evidence" disabled={updating} aria-pressed={message.vote === "missed"} onClick={() => act("missed")}><Icon name="dislike" size={16}/></button>
      </>}
    </div>
  );
}
