const ROUTE_NAMES = {
  ollama_fallback: "Local general answer", search_again: "Search again",
  web: "Archived web search", visual: "Archived image reading", research: "Local search by question",
  calculator: "Decimal calculator", source_conflict: "Cross-document value comparison",
  reference_notes: "Technical reference lookup", claim_check: "Checked against the cited definition",
  passage_search: "Page and section retrieval", clarify: "Clarification needed",
  study: "PDF topic search", page_reading: "PDF page lookup", worked_examples: "Worked examples",
  study_calculation: "Calculation using a cited method", study_comparison: "PDF comparison",
  pdf_retry: "Expanded PDF search with local verification",
  field_lookup: "Exact field match", image_overview: "Image overview", formula_lookup: "Equation and figure search",
  shortcut_lookup: "Numbered shortcut lookup", document_overview: "Shortcut index",
  direct: "Direct answer from one passage", vector: "Semantic search", hybrid: "Semantic + keyword search",
  expanded: "Search with neighbouring context", graph: "Multi-step relationship search",
  summary: "Document summary", comparison: "Side-by-side comparison", multipart: "Each part answered separately",
  chain: "Two-step search through a bridging entity", abstain: "Not enough evidence",
};
const name = (r) => ROUTE_NAMES[r?.split("+")[0]] || r;

export default function ResearchDetails({ details: d }) {
  const s = d.sufficiency || {};
  const feedback = d.features?.feedback || d.feedback;
  return (
    <details className="research">
      <summary>Research details</summary>
      <dl className="kv">
        <dt>Strategy</dt><dd>{name(d.route)}{d.route_attempted && d.route_attempted !== d.route ? ` (after trying ${name(d.route_attempted)})` : ""}</dd>
        {feedback && <><dt>Local feedback</dt><dd>{feedback.neighbours} similar rated queries
          {feedback.prefer_hybrid && " · hybrid preferred"}{feedback.widen && " · wider search"}
          {feedback.threshold > feedback.base_threshold && " · threshold raised from " + feedback.base_threshold + " to " + feedback.threshold}</dd></>}
        {d.confidence && <><dt>Confidence</dt><dd>{d.confidence.label} · {d.confidence.score}</dd></>}
        {d.verification && d.answer_type==="local_llm_synthesis" && <><dt>Answer type</dt><dd>Source-checked rewrite</dd></>}
        {d.web_queries != null && <><dt>Web queries</dt><dd>{d.web_queries}</dd></>}
        {["documents","research"].includes(d.mode) && <>
          {s.score != null && <><dt>Evidence score</dt><dd>{s.score} (threshold {s.threshold ?? "–"})</dd></>}
          <dt>Chunks used</dt><dd>{d.chunks_retrieved ?? 0} retrieved, {d.chunks_added_by_expansion ?? 0} added by context expansion</dd>
          <dt>Rounds / hops</dt><dd>{d.rounds} retrieval round{d.rounds === 1 ? "" : "s"}, {d.hop_count} relationship hop{d.hop_count === 1 ? "" : "s"}</dd>
        </>}
        {d.passage_search?.length > 0 && <>
          <dt>Matched passages</dt>
          <dd>{d.passage_search.map((hit, i) => (
            <div key={i}>{hit.page ? `Page ${hit.page}` : `Section ${i + 1}`} · {hit.chunks.length} chunk{hit.chunks.length === 1 ? "" : "s"} · {Math.round(hit.coverage * 100)}% weighted term overlap</div>
          ))}</dd>
        </>}
        {d.normalized_query && d.normalized_query !== d.resolved_query && <><dt>Search question</dt><dd>{d.normalized_query}</dd></>}
        {d.resolved_query && <><dt>{d.route === "reference_notes" ? "Search terms" : "Follow-up interpreted as"}</dt><dd>{d.resolved_query}</dd></>}
        {d.summary_method && <><dt>Summary method</dt><dd>{d.summary_method}</dd></>}
        {d.question_type && <><dt>Question type</dt><dd>{d.question_type}{d.question_profile?.secondary?.length ? ` (also ${d.question_profile.secondary.join(", ")})` : ""}{d.question_profile?.multi_hop ? ", multi-hop" : ""}</dd></>}
        {d.decomposition?.kind && d.decomposition.kind !== "none" && <><dt>Broken into</dt><dd>{d.decomposition.kind}: {(d.decomposition.subqueries || []).join(" | ")}{d.decomposition.chain ? ` → then “${d.decomposition.chain.outer}”` : ""}</dd></>}
        {d.rerank?.method && d.rerank.method !== "off" && <><dt>Reranking</dt><dd>{d.rerank.method}: {d.rerank.candidates} candidates, {d.rerank.moved_into_top_k} moved into the top results, {d.rerank.ms} ms{d.rerank.note ? ` (${d.rerank.note})` : ""}</dd></>}
        {d.chain?.length > 0 && <><dt>Bridging</dt><dd>{d.chain.map((x) => x.hop === 1 ? `hop 1 “${x.question}” found ${x.bridges?.join(" / ") || "nothing"}` : `hop 2 “${x.question}”`).join("; ")}</dd></>}
        {d.route === "abstain" ? <><dt>Grounding check</dt><dd>No answer to verify</dd></> : d.verification?.method && <><dt>Grounding check</dt><dd>{d.verification.grounding != null ? `${Math.round(d.verification.grounding * 100)}% of statements supported — ` : ""}{d.verification.method}{d.verification.statements_removed ? `; ${d.verification.statements_removed} removed` : ""}</dd></>}
        {d.calculation && <><dt>Calculation</dt><dd>{d.calculation.ok ? d.calculation.expression : `not computed: ${d.calculation.reason || "operands not found"}`}</dd></>}
        {d.route === "ollama_fallback" && <>
          <dt>Document search</dt><dd>Insufficient evidence{d.document_score != null ? ` · score ${d.document_score}` : ""}</dd>
          <dt>Local model</dt><dd>{d.model}</dd>
        </>}
        {d.ollama_fallback_reason && <><dt>Ollama fallback</dt><dd>{d.ollama_fallback_reason}</dd></>}
        {d.model && d.route !== "ollama_fallback" && d.external_api_calls > 0 && <><dt>Model</dt><dd>{d.model}</dd></>}
        {d.local_llm_fallback_reason && <><dt>Model output</dt><dd>{d.local_llm_fallback_reason}</dd></>}
        <dt>Latency</dt><dd>retrieval {d.retrieval_ms ?? 0} ms, generation {d.generation_ms ?? 0} ms</dd>
        <dt>External API</dt><dd>{d.external_api_calls} call{d.external_api_calls === 1 ? "" : "s"}{d.cost_excludes_tools ? " · check provider costs" : ", estimated $" + (d.estimated_cost_usd ?? 0).toFixed(6)}</dd>
        {d.cost_units != null && <><dt>Cost units</dt><dd>{d.cost_units}</dd></>}
      </dl>
      {d.steps?.length > 0 && (
        <ol className="steps">
          {d.steps.map((st, i) => (
            <li key={i}>
              <strong>{name(st.stage)}</strong>: {st.reason}
              {st.score != null && <span className="muted"> · score {st.score}{st.sufficient ? ", sufficient" : ""}</span>}
            </li>
          ))}
        </ol>
      )}
      {d.hops?.length > 0 && (
        <ul className="hops">
          {d.hops.map((h, i) => <li key={i}>Hop {h.hop}: {h.from || h.entity} {h.relation ? `— ${h.relation} →` : ""} {h.to || ""}</li>)}
        </ul>
      )}
      {s.checks && (
        <ul className="checks">
          {Object.entries(s.checks).map(([k, v]) => <li key={k} className={v ? "pass" : "fail"}>{v ? "✓" : "✗"} {k.replaceAll("_", " ")}</li>)}
        </ul>
      )}
    </details>
  );
}
