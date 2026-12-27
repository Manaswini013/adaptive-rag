import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import {Icon} from "./components/Art.jsx";
import Sidebar from "./components/Sidebar.jsx";
import Chat from "./components/Chat.jsx";
import Library from "./components/Library.jsx";
import Evaluation from "./components/Evaluation.jsx";

export default function App() {
  const [view, setView] = useState("chat");
  const [conversations, setConversations] = useState([]);
  const [activeId, setActiveId] = useState(null);
  const [chatKey, setChatKey] = useState(0);
  const [documents, setDocuments] = useState([]);
  const [health, setHealth] = useState(null);
  const [useOllama, setUseOllama] = useState(() => {
    try { return localStorage.getItem("rag.ollamaFallback") !== "off"; }
    catch { return true; }
  });
  function changeOllama(value) {
    setUseOllama(value);
    try { localStorage.setItem("rag.ollamaFallback", value ? "on" : "off"); }
    catch { /* The switch still works for this session. */ }
  }
  const [sidebarOpen, setSidebarOpen] = useState(()=>window.matchMedia("(min-width: 821px)").matches);
  const [search,setSearch]=useState(false);
  const [theme,setTheme]=useState(()=>{
    try { const saved=localStorage.getItem("rag.theme"); if(["dark","light"].includes(saved)) return saved; } catch {}
    return window.matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";
  });
  useEffect(()=>{
    document.documentElement.dataset.theme=theme;
    try {localStorage.setItem("rag.theme",theme);} catch {}
  },[theme]);
  useEffect(()=>{
    const media=window.matchMedia("(min-width: 821px)");
    const resize=()=>setSidebarOpen(media.matches);
    const keys=e=>{
      if(document.querySelector("dialog[open]")) return;
      if((e.ctrlKey||e.metaKey) && e.key.toLowerCase()==="k"){
        e.preventDefault();setSidebarOpen(true);setSearch(true);
      }else if(e.key==="Escape" && !media.matches) setSidebarOpen(false);
    };
    media.addEventListener("change",resize);window.addEventListener("keydown",keys);
    return ()=>{media.removeEventListener("change",resize);window.removeEventListener("keydown",keys);};
  },[]);
  const [backendError, setBackendError] = useState("");
  const [caps, setCaps] = useState(null);

  const refreshConversations = useCallback(() => api.conversations().then((r) => setConversations(r.conversations)).catch(() => {}), []);
  const refreshDocuments = useCallback(() => api.documents().then((r) => setDocuments(r.documents)).catch(() => {}), []);

  useEffect(() => {
    api.health().then((h) => { setHealth(h); setBackendError(""); })
      .catch(() => setBackendError("The server is unavailable. Run start-app.bat and open the address it displays."));
    api.capabilities().then(setCaps).catch(() => {});
    refreshConversations();
    refreshDocuments();
  }, [refreshConversations, refreshDocuments]);

  // While any document is still being read/OCR'd/embedded, poll so progress and the final status appear by themselves.
  const working = documents.some((d) => d.status === "pending" || d.status === "indexing");
  useEffect(() => {
    if (!working) return;
    const t = setInterval(refreshDocuments, 1500);
    return () => clearInterval(t);
  }, [working, refreshDocuments]);

  const go = (v) => { setView(v); setSearch(false); if(window.matchMedia("(max-width:820px)").matches) setSidebarOpen(false); };

  const openChat = id => {
    setActiveId(id);
    setChatKey(k => k + 1);
    go("chat");
  };

  const header=(left,right)=><header className="topbar">
    {!sidebarOpen && <>
      <button className="icon-btn" onClick={()=>setSidebarOpen(true)} aria-label="Open sidebar"><Icon name="panel" size={20}/></button>
      <button className="icon-btn" onClick={()=>openChat(null)} aria-label="New chat"><Icon name="compose" size={20}/></button>
    </>}
    {left}
    <div className="top-actions">{right}
      <button className="icon-btn" title={theme==="dark"?"Light mode":"Dark mode"}
        aria-label={theme==="dark"?"Light mode":"Dark mode"}
        onClick={()=>setTheme(theme==="dark"?"light":"dark")}><Icon name={theme==="dark"?"sun":"moon"} size={20}/></button>
    </div>
  </header>;
  return (
    <div className="app">
      <Sidebar
        open={sidebarOpen}
        onClose={() => {setSidebarOpen(false);setSearch(false);}}
        search={search} setSearch={setSearch} healthy={!!health}
        ollama={health?.ollama_fallback} useOllama={useOllama} changeOllama={changeOllama}
        onRename={async (id,title)=>{await api.renameConversation(id,title); await refreshConversations();}}
        view={view}
        conversations={conversations}
        activeId={activeId}
        onNewChat={() => openChat(null)}
        onSelect={openChat}
        onDelete={async (id) => { await api.deleteConversation(id); if (id === activeId) openChat(null); await refreshConversations(); }}
        onView={go}
        docCount={documents.length}
      />
      <main className="main">
        {view!=="chat" && header(<button className="back-chat" onClick={()=>go("chat")}><Icon name="chat"/>Back to chat</button>)}
        {backendError && <div className="banner error" role="alert">{backendError}</div>}
        {view === "chat" && (
          <Chat
            key={chatKey}
            conversationId={activeId}
            documents={documents}
            header={header}
            ollamaModel={health?.ollama_fallback ? health.local_llm_model : ""}
            useOllama={useOllama}
            onConversationCreated={(id) => { setActiveId(id); refreshConversations(); }}
            onUploaded={refreshDocuments}
          />
        )}
        {view === "library" && <Library documents={documents} refresh={refreshDocuments} caps={caps} />}
        {view === "research" && <Evaluation />}
      </main>
    </div>
  );
}
