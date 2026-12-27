import {useState, useRef, useEffect} from "react";
import {Icon} from "./Art.jsx";

export default function Sidebar({open, onClose, view, conversations, activeId, onNewChat, onSelect,
  onDelete, onRename, onView, docCount, useOllama, changeOllama, ollama, search, setSearch, healthy}) {
  const [filter,setFilter]=useState("");
  const [edit,setEdit]=useState(null);
  const [title,setTitle]=useState("");
  const [error,setError]=useState("");
  const dialog=useRef(null);
  const searchInput=useRef(null);
  useEffect(()=>{
    if(search) searchInput.current?.focus();
    else setFilter("");
  },[search]);
  useEffect(()=>{
    if(!edit) return;
    setTitle(edit.chat.title);
    setError("");
    const el=dialog.current;
    el.showModal();
    return ()=>el.close();
  },[edit]);
  const shown=conversations.filter(c=>c.title.toLowerCase().includes(filter.trim().toLowerCase()));
  function select(id){setSearch(false); onSelect(id);}
  async function apply(e){
    e.preventDefault();
    try {
      if(edit.remove) await onDelete(edit.chat.id);
      else if(title.trim()) await onRename(edit.chat.id,title.trim());
      setEdit(null);
    }catch(err){setError(err.message);}
  }
  return <>
    {open && <div className="scrim" onClick={onClose}/>}
    <nav className={`sidebar ${open ? "open" : ""}`} aria-label="Conversations and pages">
      <div className="brand">
        <img width="33" height="33" alt="" src="/mark.svg"/>Adaptive RAG
        <button className="icon-btn" aria-label="Close sidebar" onClick={onClose} title="Close sidebar"><Icon name="panel" size={19}/></button>
      </div>
      <button className="new-chat" onClick={onNewChat}><Icon name="compose" size={19}/>New chat</button>
      <div className="nav-links">
        {search ? <div className="filter"><Icon name="search" size={17}/><input ref={searchInput} placeholder="Search chat titles" aria-label="Search chat titles"
          onKeyDown={e=>{if(e.key==="Escape"){e.stopPropagation();setSearch(false);} if(e.key==="Enter" && shown.length) select(shown[0].id);}}
          value={filter} onChange={e=>setFilter(e.target.value)}/>
          <button className="icon-btn" onClick={()=>setSearch(false)} aria-label="Close search"><Icon name="close" size={16}/></button></div> :
          <button className="nav-item" onClick={()=>setSearch(true)}><Icon name="search" size={19}/>Search chats<kbd>Ctrl K</kbd></button>}
        <button className={`nav-item ${view==="library" ? "active":""}`} onClick={()=>onView("library")}>
          <Icon name="docs" size={19}/>Documents<span className="count">{docCount}</span></button>
        <button className={`nav-item ${view==="research" ? "active":""}`} onClick={()=>onView("research")}>
          <Icon name="chart" size={19}/>Research results</button>
      </div>
      <div className="history-label">{filter.trim()?"Search results":"Recent chats"}</div>
      <ul className="history">
        {!shown.length && <li className="history-empty">{filter.trim()?"No matching chats":"No conversations yet."}</li>}
        {shown.map(c=><li key={c.id} className={c.id===activeId && view==="chat" ? "active":""}>
          <button className="history-item" onClick={()=>select(c.id)} title={c.title}>{c.title}</button>
          <button className="icon-btn history-more" aria-label={`Manage chat ${c.title}`} title="Rename or delete" onClick={()=>setEdit({chat:c})}>
            <Icon name="more" size={17}/></button>
        </li>)}
      </ul>
      <div className="local-state">
        <div className="device"><Icon name="cpu" size={21}/></div>
        {ollama ? <button role="switch" aria-checked={useOllama} aria-label="Ollama fallback"
          title="Offer a local answer when your sources are insufficient" onClick={()=>changeOllama(!useOllama)}>
          <span>Ollama fallback<small>{useOllama?"Ask before use":"Off"}</small></span>
          <i className="toggle"/></button> :
          <span>Document search<small>{healthy?"Local workspace":"Connecting…"}</small></span>}
      </div>
    </nav>
    {edit && <dialog ref={dialog} className="small-dialog" onCancel={()=>setEdit(null)} aria-labelledby="manage">
      <form onSubmit={apply}>
        <div className="dialog-head"><h2 id="manage">{edit.remove?"Delete this chat?":"Manage chat"}</h2>
          <button className="icon-btn" type="button" aria-label="Close" onClick={()=>setEdit(null)}><Icon name="close"/></button></div>
        {edit.remove ? <p>“{edit.chat.title}” and its messages will be removed. This can’t be undone.</p> :
          <input autoFocus aria-label="Chat title" maxLength="120" value={title} onChange={e=>setTitle(e.target.value)}/>}
        {error && <p role="alert">{error}</p>}
        <div className="dialog-buttons">
          {!edit.remove && <button className="danger remove" type="button" onClick={()=>setEdit({...edit,remove:true})}><Icon name="trash" size={16}/> Delete</button>}
          <button type="button" onClick={()=>setEdit(null)}>Cancel</button>
          <button className={edit.remove?"danger-fill":"primary"} disabled={!edit.remove && !title.trim()}>{edit.remove?"Delete chat":"Save"}</button>
        </div>
      </form>
    </dialog>}
  </>;
}
