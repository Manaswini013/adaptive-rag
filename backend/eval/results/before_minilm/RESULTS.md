# Evaluation results (2026-12-23 09:23:21)

Dataset: `dataset.jsonl` (35 questions). Embedding model: `sentence-transformers/all-MiniLM-L6-v2`

## Baselines

| Baseline | Acc. | Ans. acc. | Abstain acc. | Recall@5 | MRR | Evid. compl. | Cite prec. | Cite cov. | Unsupp. | Dup. raw | Chunks | Rounds | Retr. ms | Cost units |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 74.3% | 69.0% | 100.0% | 0.925 | 0.891 | 0.925 | 0.960 | 0.960 | 0.000 | 0.000 | 5.000 | 1.000 | 17.2 | 1.000 |
| B2_vector_overlap | 74.3% | 69.0% | 100.0% | 0.943 | 0.891 | 0.943 | 0.960 | 0.960 | 0.000 | 0.025 | 5.000 | 1.000 | 18.7 | 1.000 |
| B3_hybrid | 80.0% | 75.9% | 100.0% | 1.000 | 0.957 | 1.000 | 0.963 | 0.963 | 0.000 | 0.025 | 5.000 | 1.000 | 4.700 | 2.000 |
| B4_context_expanded | 80.0% | 75.9% | 100.0% | 1.000 | 0.957 | 1.000 | 0.963 | 0.963 | 0.000 | 0.027 | 5.086 | 2.000 | 8.880 | 3.000 |
| B5_graph_always | 80.0% | 75.9% | 100.0% | 1.000 | 0.957 | 1.000 | 0.963 | 0.963 | 0.000 | 0.030 | 6.257 | 3.000 | 10.3 | 6.000 |
| B6_adaptive | 80.0% | 75.9% | 100.0% | 0.966 | 0.909 | 1.000 | 0.982 | 0.964 | 0.000 | 0.017 | 4.486 | 1.457 | 11.4 | 2.371 |

## Accuracy by question category

| Baseline | injection | keyword | multi_chunk | multi_document | multi_hop | neighbor | no_evidence | simple |
|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 100.0% | 80.0% | 0.0% | 66.7% | 40.0% | 100.0% | 100.0% | 87.5% |
| B2_vector_overlap | 100.0% | 80.0% | 0.0% | 66.7% | 40.0% | 100.0% | 100.0% | 87.5% |
| B3_hybrid | 100.0% | 80.0% | 0.0% | 66.7% | 60.0% | 100.0% | 100.0% | 100.0% |
| B4_context_expanded | 100.0% | 80.0% | 0.0% | 66.7% | 60.0% | 100.0% | 100.0% | 100.0% |
| B5_graph_always | 100.0% | 80.0% | 0.0% | 66.7% | 60.0% | 100.0% | 100.0% | 100.0% |
| B6_adaptive | 100.0% | 80.0% | 0.0% | 66.7% | 60.0% | 100.0% | 100.0% | 100.0% |

## Cost comparison

Against **B5_graph_always**: cost units 60.5% lower, retrieval latency -10.2% lower, accuracy difference +0.0 points.


## Routes chosen by the adaptive router

abstain: 7, direct: 7, hybrid: 9, multipart: 1, vector: 11

## Sufficiency-threshold sensitivity (adaptive router)

| Threshold | Acc. | Ans. acc. | False answers on unanswerable | Abstained on answerable | Cost units |
|---|---|---|---|---|---|
| 0.5 | 82.9% | 79.3% | 0.0% | 3.5% | 2.257 |
| 0.55 | 82.9% | 79.3% | 0.0% | 3.5% | 2.257 |
| 0.6 | 80.0% | 75.9% | 0.0% | 3.5% | 2.371 |
| 0.65 | 80.0% | 75.9% | 0.0% | 3.5% | 2.371 |
| 0.7 | 74.3% | 69.0% | 0.0% | 10.3% | 2.629 |
| 0.75 | 68.6% | 62.1% | 0.0% | 20.7% | 2.943 |
| 0.8 | 65.7% | 58.6% | 0.0% | 27.6% | 3.229 |

The sweep uses the same questions as the main table, so it is a sensitivity analysis, not an unbiased calibration. Calibrate on a separate labelled set for your own documents.
