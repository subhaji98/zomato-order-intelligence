import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

DOCS_PATH = ROOT / "data" / "help_center.json"
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OUTPUT_PATH = ROOT / "experiments" / "partD4_similarity_calibration.csv"
REPORT_PATH = ROOT / "reports" / "partD4_similarity_calibration.md"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def main():
    docs = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
    questions = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    assert len(docs) == 18, "Expected 18 help-center documents."
    assert len(questions) == 16, "Expected 16 golden questions."

    model = SentenceTransformer(MODEL_NAME)

    document_texts = [d["text"] for d in docs]
    document_ids = [d["doc_id"] for d in docs]

    doc_vectors = model.encode(
        document_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    query_texts = [q["question"] for q in questions]

    query_vectors = model.encode(
        query_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    similarities = query_vectors @ doc_vectors.T

    records = []

    for i, question in enumerate(questions):
        order = np.argsort(similarities[i])[::-1]
        best_index = int(order[0])

        predicted_id = document_ids[best_index]
        expected_id = question["expected_doc_id"]
        score = float(similarities[i, best_index])

        records.append({
            "question_id": i + 1,
            "question": question["question"],
            "expected_doc_id": expected_id,
            "predicted_doc_id": predicted_id,
            "top1_similarity": score,
            "correct_top1": int(predicted_id == expected_id)
        })

    results = pd.DataFrame(records)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(OUTPUT_PATH, index=False)

    print("\nTOP-1 SIMILARITY RESULTS")
    print(
        results[
            ["question_id", "expected_doc_id", "predicted_doc_id",
             "top1_similarity", "correct_top1"]
        ].to_string(index=False)
    )

    print("\nTHRESHOLD ANALYSIS")

    threshold_rows = []

    for threshold in np.arange(0.20, 0.81, 0.01):
        accepted = results["top1_similarity"] >= threshold
        accepted_count = int(accepted.sum())
        correct_count = int(
            ((results["correct_top1"] == 1) & accepted).sum()
        )
        false_accepts = accepted_count - correct_count

        precision = (
            correct_count / accepted_count
            if accepted_count else 0.0
        )

        coverage = accepted_count / len(results)

        threshold_rows.append({
            "threshold": round(float(threshold), 2),
            "accepted": accepted_count,
            "correct_answers": correct_count,
            "false_accepts": false_accepts,
            "accepted_precision": precision,
            "coverage": coverage
        })

    sweep = pd.DataFrame(threshold_rows)

    perfect = sweep[sweep["accepted_precision"] == 1.0]

    if not perfect.empty:
        selected = perfect.sort_values(
            ["coverage", "threshold"],
            ascending=[False, True]
        ).iloc[0]
        selection_reason = (
            "Highest coverage among thresholds with no false accepts "
            "on the golden set."
        )
    else:
        selected = sweep.sort_values(
            ["accepted_precision", "coverage"],
            ascending=[False, False]
        ).iloc[0]
        selection_reason = (
            "Highest accepted precision, with coverage as tie-breaker. "
            "No threshold achieved zero false accepts."
        )

    print("\nBEST CANDIDATE THRESHOLD:")
    print(selected.to_string())
    print("\nSELECTION REASON:")
    print(selection_reason)

    print("\nTOP THRESHOLD CANDIDATES:")
    print(
        sweep.sort_values(
            ["accepted_precision", "coverage"],
            ascending=[False, False]
        ).head(10).to_string(index=False)
    )

    report = [
        "# Part D4 - Similarity Guardrail Calibration",
        "",
        f"- Documents: {len(docs)}",
        f"- Golden questions: {len(questions)}",
        f"- Embedding model: {MODEL_NAME}",
        f"- Correct top-1 predictions: {int(results['correct_top1'].sum())}/{len(results)}",
        f"- Selected candidate threshold: {selected['threshold']:.2f}",
        f"- Accepted questions at selected threshold: {int(selected['accepted'])}",
        f"- Correct accepted answers: {int(selected['correct_answers'])}",
        f"- False accepts: {int(selected['false_accepts'])}",
        f"- Accepted precision: {selected['accepted_precision']:.4f}",
        f"- Coverage: {selected['coverage']:.4f}",
        f"- Selection reason: {selection_reason}",
        "",
        "This threshold is calibrated on the small synthetic golden set. "
        "It is a development estimate, not a production guarantee.",
        "",
        "## Similarity results",
        "",
        results.to_markdown(index=False),
        "",
        "## Threshold sweep",
        "",
        sweep.to_markdown(index=False)
    ]

    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print("\nSaved:", OUTPUT_PATH)
    print("Saved:", REPORT_PATH)
    print("\nVerification: PASS")

if __name__ == "__main__":
    main()
