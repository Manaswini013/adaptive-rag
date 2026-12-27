# Evaluation results (2026-10-22 08:10:51)

Dataset: `dataset.jsonl` (35 questions). Embedding model: `fallback/hashing-ngram-384-v1` **(fallback hashing embedder: sentence-transformers model was unavailable in this run)**

## Baselines

| Baseline | Acc. | Ans. acc. | Abstain acc. | Recall@5 | MRR | Evid. compl. | Cite prec. | Cite cov. | Unsupp. | Dup. raw | Chunks | Rounds | Retr. ms | Cost units |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 68.6% | 62.1% | 100.0% | 0.983 | 0.937 | 0.983 | 0.932 | 0.932 | 0.000 | 0.000 | 5.000 | 1.000 | 6.609 | 1.000 |
| B2_vector_overlap | 65.7% | 58.6% | 100.0% | 0.983 | 0.937 | 0.983 | 0.929 | 0.929 | 0.000 | 0.024 | 5.000 | 1.000 | 6.371 | 1.000 |
| B3_hybrid | 68.6% | 62.1% | 100.0% | 1.000 | 0.960 | 1.000 | 0.929 | 0.952 | 0.000 | 0.022 | 5.000 | 1.000 | 6.297 | 2.000 |
| B4_context_expanded | 68.6% | 62.1% | 100.0% | 1.000 | 0.960 | 1.000 | 0.929 | 0.952 | 0.000 | 0.026 | 5.086 | 2.000 | 13.3 | 3.000 |
| B5_graph_always | 68.6% | 62.1% | 100.0% | 1.000 | 0.960 | 1.000 | 0.929 | 0.952 | 0.000 | 0.029 | 6.229 | 3.000 | 19.9 | 6.000 |
| B6_adaptive | 68.6% | 62.1% | 100.0% | 0.983 | 0.954 | 0.983 | 1.000 | 0.976 | 0.000 | 0.019 | 4.429 | 1.971 | 17.0 | 3.029 |

## Accuracy by question category

| Baseline | injection | keyword | multi_chunk | multi_document | multi_hop | neighbor | no_evidence | simple |
|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 100.0% | 80.0% | 33.3% | 33.3% | 40.0% | 100.0% | 100.0% | 62.5% |
| B2_vector_overlap | 100.0% | 80.0% | 0.0% | 33.3% | 40.0% | 100.0% | 100.0% | 62.5% |
| B3_hybrid | 100.0% | 80.0% | 0.0% | 33.3% | 60.0% | 100.0% | 100.0% | 62.5% |
| B4_context_expanded | 100.0% | 80.0% | 0.0% | 33.3% | 60.0% | 100.0% | 100.0% | 62.5% |
| B5_graph_always | 100.0% | 80.0% | 0.0% | 33.3% | 60.0% | 100.0% | 100.0% | 62.5% |
| B6_adaptive | 100.0% | 80.0% | 0.0% | 33.3% | 40.0% | 100.0% | 100.0% | 75.0% |

## Cost comparison

Against **B5_graph_always**: cost units 49.5% lower, retrieval latency 14.5% lower, accuracy difference +0.0 points.


## Routes chosen by the adaptive router

abstain: 14, direct: 8, hybrid: 7, vector: 6

## Sufficiency-threshold sensitivity (adaptive router)

| Threshold | Acc. | Ans. acc. | False answers on unanswerable | Abstained on answerable | Cost units |
|---|---|---|---|---|---|
| 0.5 | 71.4% | 65.5% | 0.0% | 24.1% | 2.943 |
| 0.55 | 71.4% | 65.5% | 0.0% | 24.1% | 2.943 |
| 0.6 | 68.6% | 62.1% | 0.0% | 27.6% | 3.029 |
| 0.65 | 68.6% | 62.1% | 0.0% | 27.6% | 3.029 |
| 0.7 | 62.9% | 55.2% | 0.0% | 41.4% | 3.486 |
| 0.75 | 60.0% | 51.7% | 0.0% | 44.8% | 3.571 |
| 0.8 | 54.3% | 44.8% | 0.0% | 51.7% | 3.771 |

The sweep uses the same questions as the main table, so it is a sensitivity analysis, not an unbiased calibration. Calibrate on a separate labelled set for your own documents.
