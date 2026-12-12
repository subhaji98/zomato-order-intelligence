
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

DOCS_PATH = ROOT / "data" / "help_center.json"
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
CALIBRATION_PATH = ROOT / "experiments" / "partD4_similarity_calibration.csv"

OUTPUT_PATH = ROOT / "experiments" / "partD4_grounded_answers.csv"
REPORT_PATH = ROOT / "reports" / "partD4_grounded_answers.md"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.48


def retrieve_answer(question, model, documents, document_vectors):
    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )[0]

    similarities = document_vectors @ query_vector
    best_index = int(np.argmax(similarities))

    best_document = documents[best_index]
    similarity = float(similarities[best_index])

    if similarity < SIMILARITY_THRESHOLD:
        return {
            "answer": (
                "I could not find a sufficiently relevant policy "
                "in the help center. Please contact customer support "
                "for further assistance."
            ),
            "status": "abstained",
            "source_doc_id": "",
            "similarity": similarity
        }

    return {
        "answer": best_document["text"],
        "status": "answered",
        "source_doc_id": best_document["doc_id"],
        "similarity": similarity
    }


def main():
    documents = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
    questions = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    calibration = pd.read_csv(CALIBRATION_PATH)

    assert len(documents) == 18
    assert len(questions) == 16
    assert len(calibration) == 16
    assert 0 < SIMILARITY_THRESHOLD < 1

    model = SentenceTransformer(MODEL_NAME)

    document_vectors = model.encode(
        [d["text"] for d in documents],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    records = []

    for i, item in enumerate(questions):
        result = retrieve_answer(
            item["question"],
            model,
            documents,
            document_vectors
        )

        correct = (
            result["source_doc_id"] == item["expected_doc_id"]
            if result["status"] == "answered"
            else False
        )

        records.append({
            "question_id": i + 1,
            "question": item["question"],
            "expected_doc_id": item["expected_doc_id"],
            "answer": result["answer"],
            "status": result["status"],
            "source_doc_id": result["source_doc_id"],
            "similarity": result["similarity"],
            "correct_source": int(correct)
        })

    results = pd.DataFrame(records)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(OUTPUT_PATH, index=False)

    answered = results[results["status"] == "answered"]
    abstained = results[results["status"] == "abstained"]

    correct_answers = int(answered["correct_source"].sum())
    wrong_answers = len(answered) - correct_answers

    accepted_precision = (
        correct_answers / len(answered) if len(answered) else 0
    )

    coverage = len(answered) / len(results)

    assert len(results) == 16
    assert results["question_id"].is_unique
    assert results["answer"].notna().all()
    assert (results.loc[
        results["status"] == "answered", "source_doc_id"
    ] != "").all()

    report = [
        "# Part D4 - Grounded Answer Generation",
        "",
        "## Configuration",
        f"- Documents: {len(documents)}",
        f"- Golden questions: {len(questions)}",
        f"- Embedding model: {MODEL_NAME}",
        f"- Similarity threshold: {SIMILARITY_THRESHOLD}",
        "- Answer method: extractive policy-grounded response",
        "",
        "## Evaluation",
        f"- Total questions: {len(results)}",
        f"- Answered: {len(answered)}",
        f"- Abstained: {len(abstained)}",
        f"- Correct sources among answered: {correct_answers}",
        f"- Incorrect sources among answered: {wrong_answers}",
        f"- Accepted precision: {accepted_precision:.4f}",
        f"- Coverage: {coverage:.4f}",
        "",
        "The system returns the exact retrieved policy text and its document ID. "
        "It does not invent policy details or generate unsupported promises.",
        "",
        "The threshold was calibrated on the same small synthetic golden set. "
        "Results are development evidence, not a production guarantee.",
        "",
        "## Per-question results",
        "",
        results.to_markdown(index=False)
    ]

    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print("\nGROUNDED ANSWER RESULTS")
    print(
        results[
            ["question_id", "status", "source_doc_id",
             "similarity", "correct_source"]
        ].to_string(index=False)
    )

    print("\nSUMMARY")
    print("Answered:", len(answered))
    print("Abstained:", len(abstained))
    print("Correct sources:", correct_answers)
    print("Incorrect sources:", wrong_answers)
    print("Accepted precision:", round(accepted_precision, 4))
    print("Coverage:", round(coverage, 4))

    print("\nSaved:", OUTPUT_PATH)
    print("Saved:", REPORT_PATH)
    print("Verification: PASS")


if __name__ == "__main__":
    main()
