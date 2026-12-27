# Evaluation results (2026-12-23 09:36:35)

Dataset: `dataset.jsonl` (35 questions). Embedding model: `fallback/hashing-ngram-384-v1` (deterministic fallback)

## Baselines

| Baseline | Acc. | Ans. acc. | Abstain acc. | Recall@5 | MRR | Evid. compl. | Cite prec. | Cite cov. | Unsupp. | Dup. raw | Chunks | Rounds | Retr. ms | Cost units |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 88.6% | 86.2% | 100.0% | 0.983 | 0.943 | 0.983 | 0.963 | 0.982 | 0.000 | 0.000 | 5.000 | 1.000 | 3.466 | 1.000 |
| B2_vector_overlap | 88.6% | 86.2% | 100.0% | 0.983 | 0.943 | 0.983 | 0.963 | 0.982 | 0.000 | 0.024 | 5.000 | 1.000 | 3.346 | 1.000 |
| B3_hybrid | 91.4% | 89.7% | 100.0% | 1.000 | 0.960 | 1.000 | 0.946 | 0.982 | 0.000 | 0.024 | 5.000 | 1.000 | 3.709 | 2.000 |
| B4_context_expanded | 91.4% | 89.7% | 100.0% | 1.000 | 0.960 | 1.000 | 0.946 | 0.982 | 0.000 | 0.028 | 5.086 | 2.000 | 6.326 | 3.000 |
| B5_graph_always | 91.4% | 89.7% | 100.0% | 1.000 | 0.960 | 1.000 | 0.946 | 0.982 | 0.000 | 0.031 | 6.171 | 3.000 | 8.223 | 6.000 |
| B6_adaptive | 100.0% | 100.0% | 100.0% | 1.000 | 0.977 | 1.000 | 1.000 | 1.000 | 0.000 | 0.017 | 4.371 | 1.571 | 12.2 | 2.400 |

Scores use cited source text or verified calculations. Recall and MRR use the recorded first-stage lists, interleaved by rank for multiple parts. Accuracy on synthetic fixtures does not establish performance on unseen documents.

## Accuracy by question category

| Baseline | injection | keyword | multi_chunk | multi_document | multi_hop | neighbor | no_evidence | simple |
|---|---|---|---|---|---|---|---|---|
| B1_vector_no_overlap | 100.0% | 100.0% | 33.3% | 66.7% | 80.0% | 100.0% | 100.0% | 100.0% |
| B2_vector_overlap | 100.0% | 100.0% | 33.3% | 66.7% | 80.0% | 100.0% | 100.0% | 100.0% |
| B3_hybrid | 100.0% | 100.0% | 33.3% | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% |
| B4_context_expanded | 100.0% | 100.0% | 33.3% | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% |
| B5_graph_always | 100.0% | 100.0% | 33.3% | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% |
| B6_adaptive | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## Cost comparison

Against **B5_graph_always**: cost units 60.0% lower, retrieval latency 48.6% higher, accuracy difference +8.6 points.


## Routes chosen by the adaptive router

abstain: 6, direct: 6, hybrid: 13, multipart: 7, vector: 3

## Sufficiency-threshold sensitivity (adaptive router)

| Threshold | Acc. | Ans. acc. | False answers on unanswerable | Abstained on answerable | Cost units |
|---|---|---|---|---|---|
| 0.5 | 100.0% | 100.0% | 0.0% | 0.0% | 2.400 |
| 0.55 | 100.0% | 100.0% | 0.0% | 0.0% | 2.400 |
| 0.6 | 100.0% | 100.0% | 0.0% | 0.0% | 2.400 |
| 0.65 | 100.0% | 100.0% | 0.0% | 0.0% | 2.400 |
| 0.7 | 94.3% | 93.1% | 0.0% | 6.9% | 2.686 |
| 0.75 | 88.6% | 86.2% | 0.0% | 13.8% | 2.943 |
| 0.8 | 77.1% | 72.4% | 0.0% | 24.1% | 3.314 |

The sweep uses the same questions as the main table, so it is a sensitivity analysis, not an unbiased calibration. Calibrate on a separate labelled set for your own documents.
