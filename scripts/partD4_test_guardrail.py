
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

DOCS_PATH = ROOT / "data" / "help_center.json"
CSV_PATH = ROOT / "experiments" / "partD4_guardrail_tests.csv"
REPORT_PATH = ROOT / "reports" / "partD4_guardrail_test_report.md"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
THRESHOLD = 0.48

TEST_QUESTIONS = [
    "What is the capital of France?",
    "Can you help me book a flight to London?",
    "Who won the last cricket World Cup?",
    "How do I repair my laptop screen?",
    "What is the weather forecast for tomorrow?"
]


def main():
    docs = json.loads(DOCS_PATH.read_text(encoding="utf-8"))

    model = SentenceTransformer(MODEL_NAME)

    doc_vectors = model.encode(
        [doc["text"] for doc in docs],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    records = []

    for question in TEST_QUESTIONS:
        query_vector = model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]

        similarities = doc_vectors @ query_vector
        score = float(np.max(similarities))

        decision = "ABSTAIN" if score < THRESHOLD else "ACCEPT"

        records.append({
            "question": question,
            "best_similarity": score,
            "threshold": THRESHOLD,
            "decision": decision,
            "expected_decision": "ABSTAIN",
            "test_pass": int(decision == "ABSTAIN")
        })

    results = pd.DataFrame(records)

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(CSV_PATH, index=False)

    passed = int(results["test_pass"].sum())
    total = len(results)

    report = [
        "# Part D4 - Unsupported Question Guardrail Test",
        "",
        f"- Embedding model: {MODEL_NAME}",
        f"- Similarity threshold: {THRESHOLD}",
        f"- Unsupported questions tested: {total}",
        f"- Correct abstentions: {passed}",
        f"- Incorrect acceptances: {total - passed}",
        f"- Pass rate: {passed / total:.4f}",
        "",
        "All test questions are unrelated to the Zomato help-center policies.",
        "The expected decision for every question is ABSTAIN.",
        "",
        "## Individual results",
        "",
        results.to_markdown(index=False),
        "",
        "This is a small synthetic negative-test set and does not guarantee "
        "rejection of every unsupported question."
    ]

    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print(results.to_string(index=False))
    print(f"\nPassed: {passed}/{total}")
    print("CSV:", CSV_PATH)
    print("Report:", REPORT_PATH)

    assert passed == total, "One or more unsupported questions were accepted."

    print("\nVerification: PASS")


if __name__ == "__main__":
    main()
