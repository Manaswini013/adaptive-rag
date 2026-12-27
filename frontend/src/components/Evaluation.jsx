import { useEffect, useState } from "react";
import { api } from "../api.js";

const pct = (v) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);
const num = (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d));

export default function Evaluation() {
  const [data, setData] = useState(null);
  const [metrics, setMetrics] = useState(null);
  useEffect(() => {
    api.evaluation().then(setData).catch((e) => setData({ available: false, message: e.message }));
    api.metrics().then(setMetrics).catch(() => {});
  }, []);
  if (!data) return <div className="page"><p className="muted">Loading…</p></div>;
  if (!data.available) return (
    <div className="page"><h1>Research results</h1>
      <p>No evaluation has been run yet. In the backend folder run <code>python -m eval.run_experiments</code>, then reload this page.</p></div>
  );
  const maxCost = Math.max(...data.baselines.map((b) => b.avg_cost_units));
  const c = data.comparison;
  return (
    <div className="page wide">
      <h1>Research results</h1>
      <p className="muted">
        Benchmark recorded {data.generated_at} on {data.questions} labelled questions. Embedding model <code>{data.environment.embedding_model}</code>
        {data.environment.embedding_is_fallback && " (fallback embedder)"}.
      </p>
      <p className="headline">
        Compared with always running graph retrieval, the adaptive router used <strong>{c.cost_units_reduction_pct}% fewer cost units</strong> and{" "}
        {Math.abs(c.retrieval_latency_reduction_pct)}% {c.retrieval_latency_reduction_pct < 0 ? "more" : "less"} retrieval time, with an accuracy difference of {c.accuracy_difference_pts > 0 ? "+" : ""}{c.accuracy_difference_pts} points.
        These are saved benchmark results. They measure the test questions only.
      </p>
      <div className="table-scroll">
        <table className="results">
          <thead><tr><th>Baseline</th><th>Accuracy</th><th>Abstain acc.</th><th>Recall@5</th><th>MRR</th><th>Evidence</th><th>Cite prec.</th><th>Cite cov.</th><th>Dup. raw</th><th>Retrieval ms</th><th>Cost</th></tr></thead>
          <tbody>
            {data.baselines.map((b) => (
              <tr key={b.baseline} className={b.baseline.startsWith("B6") ? "ours" : ""}>
                <td title={b.description}>{b.description}</td>
                <td>{pct(b.accuracy)}</td><td>{pct(b.abstention_accuracy)}</td><td>{num(b["recall@5"])}</td><td>{num(b.mrr)}</td>
                <td>{num(b.evidence_completeness)}</td><td>{num(b.citation_precision)}</td><td>{num(b.citation_coverage)}</td>
                <td>{num(b.duplicate_rate_raw, 3)}</td><td>{num(b.avg_retrieval_ms, 1)}</td>
                <td><div className="bar"><span style={{ width: `${(100 * b.avg_cost_units) / maxCost}%` }} /><em>{num(b.avg_cost_units, 1)}</em></div></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2>Accuracy by question type</h2>
      <div className="table-scroll">
        <table className="results">
          <thead><tr><th>Baseline</th>{Object.keys(data.baselines[0].accuracy_by_category).map((k) => <th key={k}>{k.replaceAll("_", " ")}</th>)}</tr></thead>
          <tbody>{data.baselines.map((b) => (
            <tr key={b.baseline} className={b.baseline.startsWith("B6") ? "ours" : ""}>
              <td>{b.baseline.replaceAll("_", " ")}</td>{Object.values(b.accuracy_by_category).map((v, i) => <td key={i}>{pct(v)}</td>)}
            </tr>))}</tbody>
        </table>
      </div>
      <h2>Sufficiency threshold sensitivity</h2>
      <div className="table-scroll">
        <table className="results">
          <thead><tr><th>Threshold</th><th>Accuracy</th><th>False answers (unanswerable)</th><th>Abstained (answerable)</th><th>Cost</th></tr></thead>
          <tbody>{data.threshold_sweep.map((r) => (
            <tr key={r.threshold}><td>{r.threshold}</td><td>{pct(r.accuracy)}</td><td>{pct(r.false_answer_rate_on_unanswerable)}</td><td>{pct(r.abstention_rate_on_answerable)}</td><td>{num(r.avg_cost_units)}</td></tr>))}</tbody>
        </table>
      </div>
      <p className="muted small">{c.note} The sweep reuses the evaluation questions, so treat it as sensitivity analysis rather than calibration.</p>
      {metrics && metrics.queries > 0 && <>
        <h2>Your chats so far</h2>
        <p className="muted">{metrics.queries} questions: {Object.entries(metrics.routes).map(([r, v]) => `${r} ${v.count} (avg ${v.avg_retrieval_ms} ms)`).join(", ")}.</p>
      </>}
    </div>
  );
}
