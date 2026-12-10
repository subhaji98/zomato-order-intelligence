# Part D3 - Retrieval Evaluation

## Evaluation setup

- Help-center documents: 18
- Golden questions: 16
- Dense model: `sentence-transformers/all-MiniLM-L6-v2`
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- BM25: rank-bm25 implementation
- Hybrid: Reciprocal Rank Fusion (RRF), combining dense and BM25 rankings
- Cross-encoder: reranks the union of the top 10 dense and BM25 candidates
- Relevance definition: the single expected document ID in the golden set
- Cutoff: K=5

## Aggregate results

| method               |   questions_evaluated |   hit_at_1 |   hit_at_3 |   hit_at_5 |   precision_at_5 |   recall_at_5 |   reciprocal_rank |
|:---------------------|----------------------:|-----------:|-----------:|-----------:|-----------------:|--------------:|------------------:|
| bm25                 |                    16 |     0.3750 |     0.6875 |     0.6875 |           0.1375 |        0.6875 |            0.5496 |
| cross_encoder_rerank |                    16 |     0.7500 |     0.8125 |     0.8125 |           0.1625 |        0.8125 |            0.7960 |
| dense                |                    16 |     0.8125 |     0.8750 |     0.9375 |           0.1875 |        0.9375 |            0.8529 |
| hybrid_rrf           |                    16 |     0.5625 |     0.6875 |     0.8750 |           0.1750 |        0.8750 |            0.6814 |

## Best method by MRR

**dense**

## Interpretation and limitations

- Hit@K measures whether the expected document appears in the first K results.
- Precision@5 is 1/5 when the expected document is retrieved in the top five, otherwise zero, because each question has one labeled relevant document.
- Recall@5 is equivalent to Hit@5 under the single-relevant-document golden-set design.
- MRR rewards methods that place the expected document closer to rank one.
- The golden set contains only 16 synthetic questions and one expected relevant document per question.
- These measurements do not establish production retrieval quality or generalization to real customer queries.
- Cross-encoder performance is measured after candidate generation; it cannot recover a relevant document absent from its candidate set.

## Reproducibility

Run from the project root:

```powershell
python scripts/partD3_retrieval_evaluation.py
```

Outputs:

- `experiments/partD3_retrieval_question_results.csv`
- `experiments/partD3_retrieval_rankings.csv`
- `experiments/partD3_retrieval_summary.csv`
- `reports/partD3_retrieval_evaluation_report.md`
