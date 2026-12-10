
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
EXPERIMENT_DIR = ROOT / "experiments"

for folder in [REPORT_DIR, EXPERIMENT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K = 5


def tokenize(text):
    return str(text).lower().split()


def rank_scores(scores):
    return np.argsort(-np.asarray(scores))


def reciprocal_rank(ranked_ids, expected_id):
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id == expected_id:
            return 1.0 / rank
    return 0.0


def calculate_metrics(ranked_ids, expected_id):
    top_k_ids = ranked_ids[:TOP_K]
    hit = int(expected_id in top_k_ids)
    reciprocal = reciprocal_rank(ranked_ids, expected_id)

    return {
        "hit_at_1": int(expected_id == ranked_ids[0]),
        "hit_at_3": int(expected_id in ranked_ids[:3]),
        "hit_at_5": hit,
        "precision_at_5": hit / TOP_K,
        "recall_at_5": hit,
        "reciprocal_rank": reciprocal,
    }


def main():
    print("Loading help-center documents and golden questions...")

    with open(DATA_DIR / "help_center.json", encoding="utf-8") as f:
        documents = json.load(f)

    with open(DATA_DIR / "golden_set.json", encoding="utf-8") as f:
        golden_questions = json.load(f)

    assert len(documents) == 18, "Expected exactly 18 help-center documents."
    assert len(golden_questions) == 16, "Expected exactly 16 golden questions."

    doc_ids = [doc["doc_id"] for doc in documents]
    doc_texts = [doc["text"] for doc in documents]

    assert len(set(doc_ids)) == len(doc_ids), "Duplicate document IDs found."

    for question in golden_questions:
        assert question["expected_doc_id"] in doc_ids, (
            f"Unknown expected document: {question['expected_doc_id']}"
        )

    print("Documents:", len(documents))
    print("Golden questions:", len(golden_questions))

    # 1. Dense semantic retrieval
    print("\nLoading dense embedding model...")
    dense_model = SentenceTransformer(EMBEDDING_MODEL)

    doc_embeddings = dense_model.encode(
        doc_texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    questions = [item["question"] for item in golden_questions]

    query_embeddings = dense_model.encode(
        questions,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    dense_scores = cosine_similarity(query_embeddings, doc_embeddings)

    # 2. BM25 lexical retrieval
    print("Building BM25 index...")
    tokenized_docs = [tokenize(text) for text in doc_texts]
    bm25 = BM25Okapi(tokenized_docs)

    # 3. TF-IDF retrieval for the hybrid component
    print("Building TF-IDF index for hybrid retrieval...")
    tfidf = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    tfidf_doc_matrix = tfidf.fit_transform(doc_texts)
    tfidf_query_matrix = tfidf.transform(questions)
    tfidf_scores = cosine_similarity(tfidf_query_matrix, tfidf_doc_matrix)

    # 4. Cross-encoder reranking
    print("\nLoading cross-encoder model...")
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)

    rows = []
    detailed_rows = []

    print("\nEvaluating all retrieval methods...")

    for index, item in enumerate(golden_questions):
        question = item["question"]
        expected_id = item["expected_doc_id"]

        # Dense rankings
        dense_ranking = rank_scores(dense_scores[index])

        # BM25 rankings
        bm25_query_scores = bm25.get_scores(tokenize(question))
        bm25_ranking = rank_scores(bm25_query_scores)

        # Hybrid rankings: reciprocal rank fusion
        rrf_scores = np.zeros(len(documents), dtype=float)
        rrf_constant = 60

        for ranking in [dense_ranking, bm25_ranking]:
            for rank, doc_index in enumerate(ranking, start=1):
                rrf_scores[doc_index] += 1.0 / (rrf_constant + rank)

        hybrid_ranking = rank_scores(rrf_scores)

        # Cross-encoder reranks the top 10 dense + BM25 candidates.
        candidate_indices = list(dict.fromkeys(
            list(dense_ranking[:10]) + list(bm25_ranking[:10])
        ))

        pairs = [
            (question, doc_texts[doc_index])
            for doc_index in candidate_indices
        ]

        cross_scores = cross_encoder.predict(
            pairs,
            show_progress_bar=False,
        )

        cross_order = np.argsort(-np.asarray(cross_scores))
        cross_ranking = [
            candidate_indices[position]
            for position in cross_order
        ]

        rankings = {
            "dense": dense_ranking,
            "bm25": bm25_ranking,
            "hybrid_rrf": hybrid_ranking,
            "cross_encoder_rerank": cross_ranking,
        }

        for method, ranking in rankings.items():
            ranked_ids = [doc_ids[i] for i in ranking]
            metrics = calculate_metrics(ranked_ids, expected_id)

            rows.append({
                "question_id": item.get("id", index + 1),
                "method": method,
                "expected_doc_id": expected_id,
                "top1_doc_id": ranked_ids[0],
                "top5_doc_ids": "|".join(ranked_ids[:TOP_K]),
                **metrics,
            })

            detailed_rows.append({
                "question_id": item.get("id", index + 1),
                "question": question,
                "method": method,
                "expected_doc_id": expected_id,
                "ranked_doc_ids": "|".join(ranked_ids),
                "reciprocal_rank": metrics["reciprocal_rank"],
            })

        print(f"Evaluated question {index + 1}/{len(golden_questions)}")

    # Save per-question results
    results = pd.DataFrame(rows)
    results_path = EXPERIMENT_DIR / "partD3_retrieval_question_results.csv"
    results.to_csv(results_path, index=False)

    details_path = EXPERIMENT_DIR / "partD3_retrieval_rankings.csv"
    pd.DataFrame(detailed_rows).to_csv(details_path, index=False)

    # Aggregate evaluation metrics
    metric_columns = [
        "hit_at_1",
        "hit_at_3",
        "hit_at_5",
        "precision_at_5",
        "recall_at_5",
        "reciprocal_rank",
    ]

    summary = (
        results.groupby("method")[metric_columns]
        .mean()
        .reset_index()
    )

    summary.insert(1, "questions_evaluated", len(golden_questions))
    summary_path = EXPERIMENT_DIR / "partD3_retrieval_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Identify the best method by MRR
    best_method = summary.sort_values(
        "reciprocal_rank", ascending=False
    ).iloc[0]["method"]

    report_lines = [
        "# Part D3 - Retrieval Evaluation",
        "",
        "## Evaluation setup",
        "",
        f"- Help-center documents: {len(documents)}",
        f"- Golden questions: {len(golden_questions)}",
        f"- Dense model: `{EMBEDDING_MODEL}`",
        f"- Cross-encoder: `{CROSS_ENCODER_MODEL}`",
        "- BM25: rank-bm25 implementation",
        "- Hybrid: Reciprocal Rank Fusion (RRF), combining dense and BM25 rankings",
        "- Cross-encoder: reranks the union of the top 10 dense and BM25 candidates",
        "- Relevance definition: the single expected document ID in the golden set",
        "- Cutoff: K=5",
        "",
        "## Aggregate results",
        "",
        summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"## Best method by MRR",
        "",
        f"**{best_method}**",
        "",
        "## Interpretation and limitations",
        "",
        "- Hit@K measures whether the expected document appears in the first K results.",
        "- Precision@5 is 1/5 when the expected document is retrieved in the top five, otherwise zero, because each question has one labeled relevant document.",
        "- Recall@5 is equivalent to Hit@5 under the single-relevant-document golden-set design.",
        "- MRR rewards methods that place the expected document closer to rank one.",
        "- The golden set contains only 16 synthetic questions and one expected relevant document per question.",
        "- These measurements do not establish production retrieval quality or generalization to real customer queries.",
        "- Cross-encoder performance is measured after candidate generation; it cannot recover a relevant document absent from its candidate set.",
        "",
        "## Reproducibility",
        "",
        "Run from the project root:",
        "",
        "```powershell",
        "python scripts/partD3_retrieval_evaluation.py",
        "```",
        "",
        "Outputs:",
        "",
        "- `experiments/partD3_retrieval_question_results.csv`",
        "- `experiments/partD3_retrieval_rankings.csv`",
        "- `experiments/partD3_retrieval_summary.csv`",
        "- `reports/partD3_retrieval_evaluation_report.md`",
        "",
    ]

    report_path = REPORT_DIR / "partD3_retrieval_evaluation_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    assert len(results) == 16 * 4
    assert summary["method"].nunique() == 4
    assert results["top1_doc_id"].notna().all()

    print("\nRETRIEVAL SUMMARY")
    print(summary.to_string(index=False))
    print("\nBest method by MRR:", best_method)
    print("\nVerification: PASS")
    print("Per-question results:", results_path)
    print("Detailed rankings:", details_path)
    print("Summary:", summary_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
