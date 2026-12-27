import { useEffect, useRef } from "react";
import {Icon} from "./Art.jsx";

export default function FallbackDialog({question,onChoose}) {
  const dialog=useRef(null);
  const cancel=useRef(null);
  useEffect(()=>{
    const el=dialog.current;
    el.showModal();
    cancel.current.focus({preventScroll:true});
    return ()=>el.close();
  },[]);
  return <dialog ref={dialog} className="small-dialog" aria-labelledby="fallback-title"
    aria-describedby="fallback-info fallback-question"
    onCancel={e=>{e.preventDefault();onChoose("cancel");}}>
    <div className="dialog-head">
      <div className="device"><Icon name="search" size={21}/></div>
      <h2 id="fallback-title">Use Ollama for this answer?</h2>
    </div>
    <p id="fallback-info">I couldn’t find enough evidence in your files. Ollama can answer from general knowledge using just this question on your computer.</p>
    <blockquote id="fallback-question">{question}</blockquote>
    <div className="dialog-buttons">
      <button className="dismiss" ref={cancel} onClick={()=>onChoose("cancel")}>Cancel</button>
      <button onClick={()=>onChoose("search_again")}>Search again</button>
      <button className="primary" onClick={()=>onChoose("use_ollama")}>Yes, use Ollama</button>
    </div>
  </dialog>;
}
