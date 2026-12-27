# Evaluation results (2026-12-23 10:25:25)

Dataset: `dataset.jsonl` (35 questions). Embedding model: `sentence-transformers/all-MiniLM-L6-v2`

## Baselines

| Baseline | Acc. | Ans. acc. | Abstain acc. | Recall@5 | MRR | Evid. compl. | Cite prec. | Cite cov. | Unsupp. | Dup. raw | Chunks | Rounds | Retr. ms | Cost units |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 82.9% | 79.3% | 100.0% | 0.925 | 0.888 | 0.925 | 0.962 | 0.962 | 0.000 | 0.000 | 5.000 | 1.000 | 18.9 | 1.000 |
| B2_vector_overlap | 85.7% | 82.8% | 100.0% | 0.943 | 0.888 | 0.943 | 0.962 | 0.981 | 0.000 | 0.025 | 5.000 | 1.000 | 15.5 | 1.000 |
| B3_hybrid | 91.4% | 89.7% | 100.0% | 1.000 | 0.957 | 1.000 | 0.946 | 0.982 | 0.000 | 0.025 | 5.000 | 1.000 | 3.077 | 2.000 |
| B4_context_expanded | 91.4% | 89.7% | 100.0% | 1.000 | 0.957 | 1.000 | 0.946 | 0.982 | 0.000 | 0.027 | 5.057 | 2.000 | 5.183 | 3.000 |
| B5_graph_always | 91.4% | 89.7% | 100.0% | 1.000 | 0.957 | 1.000 | 0.946 | 0.982 | 0.000 | 0.030 | 5.943 | 3.000 | 7.200 | 6.000 |
| B6_adaptive | 100.0% | 100.0% | 100.0% | 1.000 | 0.931 | 1.000 | 1.000 | 1.000 | 0.000 | 0.018 | 4.743 | 1.571 | 14.6 | 2.400 |

Scores use cited source text or verified calculations. Recall and MRR use the recorded first-stage lists, interleaved by rank for multiple parts. Accuracy on synthetic fixtures does not establish performance on unseen documents.

## Accuracy by question category

| Baseline | injection | keyword | multi_chunk | multi_document | multi_hop | neighbor | no_evidence | simple |
|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 100.0% | 100.0% | 0.0% | 66.7% | 80.0% | 100.0% | 100.0% | 87.5% |
| B2_vector_overlap | 100.0% | 100.0% | 33.3% | 66.7% | 80.0% | 100.0% | 100.0% | 87.5% |
| B3_hybrid | 100.0% | 100.0% | 33.3% | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% |
| B4_context_expanded | 100.0% | 100.0% | 33.3% | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% |
| B5_graph_always | 100.0% | 100.0% | 33.3% | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% |
| B6_adaptive | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## Cost comparison

Against **B5_graph_always**: cost units 60.0% lower, retrieval latency 102.4% higher, accuracy difference +8.6 points.


## Routes chosen by the adaptive router

abstain: 6, direct: 5, hybrid: 13, multipart: 7, vector: 4

## Sufficiency-threshold sensitivity (adaptive router)

| Threshold | Acc. | Ans. acc. | False answers on unanswerable | Abstained on answerable | Cost units |
|---|---|---|---|---|---|
| 0.5 | 100.0% | 100.0% | 0.0% | 0.0% | 2.400 |
| 0.55 | 100.0% | 100.0% | 0.0% | 0.0% | 2.400 |
| 0.6 | 100.0% | 100.0% | 0.0% | 0.0% | 2.400 |
| 0.65 | 100.0% | 100.0% | 0.0% | 0.0% | 2.400 |
| 0.7 | 97.1% | 96.5% | 0.0% | 3.5% | 2.514 |
| 0.75 | 91.4% | 89.7% | 0.0% | 10.3% | 2.771 |
| 0.8 | 85.7% | 82.8% | 0.0% | 13.8% | 3.029 |

The sweep uses the same questions as the main table, so it is a sensitivity analysis, not an unbiased calibration. Calibrate on a separate labelled set for your own documents.
