import { api } from "../api.js";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { ResponseActions } from "./Recall.jsx";
import ResearchDetails from "./ResearchDetails.jsx";

import {Icon} from "./Art.jsx";
import {useState} from "react";

function CopyAnswer({body,notify}) {
  const [copied,setCopied]=useState(false);
  return <button className="icon-btn" aria-label="Copy answer" title={copied?"Copied":"Copy answer"}
    onClick={async()=>{
      try{
        await navigator.clipboard.writeText(body);
        setCopied(true);
        setTimeout(()=>setCopied(false),1800);
      }catch{notify("Copy unavailable. Select the answer text to copy it.");}
    }}><Icon name={copied?"check":"copy"} size={16}/></button>;
}

const where = (c) => c.page_label || (c.page_start ? `p. ${c.page_start}${c.page_end && c.page_end !== c.page_start ? `–${c.page_end}` : ""}` : "");

// Citation markers arrive as [[n]]; turn them into links we render as chips.
const withCiteLinks = (text) => (text || "").replace(/\[\[(\d+)\]\]/g, (_, n) => `[${n}](#cite-${n})`);

export default function Message({ message, onCite, onBroaden, onOffer, change, notify, onResolve, busy }) {
  if (message.role === "user") {
    return <div className="msg user"><div className="bubble">{message.content}</div></div>;
  }
  const d = message.details || {};
  const label = { web: "Archived web search", visual: "Archived image reading",
    calculator: "Local calculation", research: "Deep search · local", source_conflict: "Conflicting sources" }[d.route];
  const fromOllama = d.route === "ollama_fallback";
  // Older conversations stored a presentation label as part of the body. Strip it only for that route.
  const prefix = d.answer_label && d.answer_label + "\n\n";
  const body = fromOllama && prefix && message.content?.startsWith(prefix)
    ? message.content.slice(prefix.length) : message.content;
  const cites = message.citations || [];
  const byN = Object.fromEntries(cites.map((c) => [String(c.n), c]));
  const sourcePills = ["claim_check", "reference_notes", "passage_search", "study", "study_comparison", "study_calculation", "page_reading", "worked_examples", "formula_lookup"].includes(message.details?.route)
    ? cites.filter((c, i) => !c.page_start || cites.findIndex((p) => p.document_id === c.document_id && p.page_start === c.page_start) === i)
    : cites;
  const components = {
    img: ({ alt }) => <span>{alt || ""}</span>,
    a: ({ href, children }) => {
      if (fromOllama) return <span>{children}</span>;
      const m = href?.match(/^#cite-(\d+)$/);
      if (m && byN[m[1]]) {
        const c = byN[m[1]];
        return (
          <button className="cite" onClick={() => onCite(c)} title={`${c.filename}${where(c) ? `, ${where(c)}` : ""}${c.ocr ? " (OCR)" : ""}`}
            aria-label={`Source ${m[1]}: ${c.filename}`}>{m[1]}</button>
        );
      }
      return <a href={href} target="_blank" rel="noreferrer">{children}</a>;
    },
  };

  return (
    <div className="msg assistant">
      {label && <div className={"tool-label " + d.route}>{label}</div>}
      {d.saved_context_id && <div className="tool-label">Local follow-up · saved sources</div>}
      <div className={`answer ${message.details?.route === "clarify" ? "clarification" : message.abstained ? "abstained" : ""}`}>
        {["visual", "web", "calculator"].includes(d.route) ? <div className="plain-output">{message.content}</div> :
          <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>{fromOllama ? (body || "") : withCiteLinks(body)}</ReactMarkdown>}
      </div>
      {d.visual_source && <a className="source-pill" target="_blank" rel="noreferrer"
        href={api.fileUrl(d.visual_source.document_id) + "#page=" + d.visual_source.page}>
        {d.visual_source.filename} · Page {d.visual_source.page}</a>}
      {d.web_sources?.length > 0 && <div className="sources-row">
        {d.web_sources.map(r => <a className="source-pill" key={r.n} target="_blank" rel="noreferrer" href={r.url}>[{r.n}] {r.title} ↗</a>)}
      </div>}
      {message.details?.image_region && cites.filter(c => /\.(?:png|jpe?g|webp|bmp)$/i.test(c.filename)).slice(0,1).map(c => {
        const region = message.details.image_region;
        const side = ({upper: "top", lower: "bottom"})[region] || region;
        const crop = ({
          left: "inset(0 50% 0 0)", right: "inset(0 0 0 50%)",
          top: "inset(0 0 50% 0)", bottom: "inset(50% 0 0 0)",
        })[side];
        return <button type="button" className="formula-card" key={c.n} onClick={() => onCite(c)}>
          <span>{c.filename}{crop ? ` · ${side} half highlighted` : ""}</span>
          <div style={{position: "relative"}}>
            <img src={api.fileUrl(c.document_id)} alt="Open original image" style={{opacity: crop ? 0.35 : 1}} />
            {crop && <img src={api.fileUrl(c.document_id)} alt="" style={{position:"absolute", inset:0, clipPath:crop}} />}
          </div>
        </button>;
      })}
      {!!message.details?.formula_figures?.length && (
        <div className="formula-list" aria-label="Original figures from the PDF">
          {message.details.formula_figures.map(({ citation, index, title }) => {
            const c = byN[citation];
            if (!c || c.file_type !== "pdf" || !c.page_start) return null;
            return <button type="button" className="formula-card" key={citation + "-" + index} onClick={() => onCite(c)}>
              <span>{title} · {where(c)}</span>
              <img loading="lazy" src={api.figureUrl(c.document_id, c.page_start, index)}
                alt={"Open the source for " + title} />
            </button>;
          })}
        </div>
      )}
      {d.verification?.statements_removed>0 && <span className="badge warn">
        Removed {d.verification.statements_removed} unsupported statement{d.verification.statements_removed!==1?"s":""}
      </span>}
      {d.ollama_fallback_reason && <div className="ollama-failure" role="status">{d.ollama_fallback_reason}</div>}
      {onOffer && <div className="followups"><button disabled={busy} onClick={onOffer}>Review options</button></div>}
      {message.abstained && !onOffer && message.suggestions?.includes("broaden") &&
        <div className="followups"><button disabled={busy} onClick={onBroaden}>Search more widely</button></div>}
      {sourcePills.length > 0 && !(message.details?.route === "document_overview" && cites.length > 12) && (
        <div className="sources-row">
          {sourcePills.map((c) => (
            <button key={c.n} className="source-pill" onClick={() => onCite(c)}>
              <span className="cite static">{c.n}</span>
              <span className="pill-name">{c.filename}</span>
              {where(c) && <span className="pill-page">{where(c)}</span>}
              {c.ocr && <span className="badge small-badge" title="Text read by OCR">OCR</span>}
              {c.role && <span className="pill-role">{c.role}</span>}
            </button>
          ))}
        </div>
      )}
      {!message.stopped && <div className="utilities">
      <CopyAnswer body={body} notify={notify}/>
      {fromOllama && <button className="icon-btn" disabled={busy} onClick={onBroaden}
        title="Search documents again" aria-label="Search documents again"><Icon name="retry" size={16}/></button>}
      <ResponseActions message={message} change={change} notify={notify} onResolve={onResolve} busy={busy} />
      {message.details && <ResearchDetails details={message.details} />}
      </div>}
    </div>
  );
}
