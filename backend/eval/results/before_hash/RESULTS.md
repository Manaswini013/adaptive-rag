# Evaluation results (2026-12-23 09:22:08)

Dataset: `dataset.jsonl` (35 questions). Embedding model: `fallback/hashing-ngram-384-v1` **(fallback hashing embedder: sentence-transformers model was unavailable in this run)**

## Baselines

| Baseline | Acc. | Ans. acc. | Abstain acc. | Recall@5 | MRR | Evid. compl. | Cite prec. | Cite cov. | Unsupp. | Dup. raw | Chunks | Rounds | Retr. ms | Cost units |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 80.0% | 75.9% | 100.0% | 0.983 | 0.943 | 0.983 | 0.963 | 0.963 | 0.000 | 0.000 | 5.000 | 1.000 | 3.711 | 1.000 |
| B2_vector_overlap | 77.1% | 72.4% | 100.0% | 0.983 | 0.943 | 0.983 | 0.962 | 0.962 | 0.000 | 0.024 | 5.000 | 1.000 | 4.274 | 1.000 |
| B3_hybrid | 80.0% | 75.9% | 100.0% | 1.000 | 0.960 | 1.000 | 0.963 | 0.963 | 0.000 | 0.022 | 5.000 | 1.000 | 4.234 | 2.000 |
| B4_context_expanded | 80.0% | 75.9% | 100.0% | 1.000 | 0.960 | 1.000 | 0.963 | 0.963 | 0.000 | 0.026 | 5.086 | 2.000 | 8.331 | 3.000 |
| B5_graph_always | 80.0% | 75.9% | 100.0% | 1.000 | 0.960 | 1.000 | 0.963 | 0.963 | 0.000 | 0.029 | 6.229 | 3.000 | 11.2 | 6.000 |
| B6_adaptive | 80.0% | 75.9% | 100.0% | 0.983 | 0.960 | 1.000 | 0.982 | 0.964 | 0.000 | 0.017 | 4.257 | 1.457 | 10.7 | 2.371 |

## Accuracy by question category

| Baseline | injection | keyword | multi_chunk | multi_document | multi_hop | neighbor | no_evidence | simple |
|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 100.0% | 80.0% | 33.3% | 66.7% | 40.0% | 100.0% | 100.0% | 100.0% |
| B2_vector_overlap | 100.0% | 80.0% | 0.0% | 66.7% | 40.0% | 100.0% | 100.0% | 100.0% |
| B3_hybrid | 100.0% | 80.0% | 0.0% | 66.7% | 60.0% | 100.0% | 100.0% | 100.0% |
| B4_context_expanded | 100.0% | 80.0% | 0.0% | 66.7% | 60.0% | 100.0% | 100.0% | 100.0% |
| B5_graph_always | 100.0% | 80.0% | 0.0% | 66.7% | 60.0% | 100.0% | 100.0% | 100.0% |
| B6_adaptive | 100.0% | 80.0% | 0.0% | 66.7% | 60.0% | 100.0% | 100.0% | 100.0% |

## Cost comparison

Against **B5_graph_always**: cost units 60.5% lower, retrieval latency 4.3% lower, accuracy difference +0.0 points.


## Routes chosen by the adaptive router

abstain: 7, direct: 8, hybrid: 9, multipart: 1, vector: 10

## Sufficiency-threshold sensitivity (adaptive router)

| Threshold | Acc. | Ans. acc. | False answers on unanswerable | Abstained on answerable | Cost units |
|---|---|---|---|---|---|
| 0.5 | 82.9% | 79.3% | 0.0% | 3.5% | 2.257 |
| 0.55 | 82.9% | 79.3% | 0.0% | 3.5% | 2.257 |
| 0.6 | 80.0% | 75.9% | 0.0% | 3.5% | 2.371 |
| 0.65 | 80.0% | 75.9% | 0.0% | 3.5% | 2.371 |
| 0.7 | 71.4% | 65.5% | 0.0% | 17.2% | 2.857 |
| 0.75 | 65.7% | 58.6% | 0.0% | 24.1% | 3.114 |
| 0.8 | 60.0% | 51.7% | 0.0% | 34.5% | 3.486 |

The sweep uses the same questions as the main table, so it is a sensitivity analysis, not an unbiased calibration. Calibrate on a separate labelled set for your own documents.
