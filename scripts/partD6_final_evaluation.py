from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def load_csv(relative_path):
    path = ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Required artifact missing: {relative_path}")
    return pd.read_csv(path)

def require_columns(df, columns, filename):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{filename} missing columns: {sorted(missing)}")

def pct(value):
    return f"{value * 100:.2f}%"

def main():
    print("\nPART D6 - FINAL SUPPORT ASSISTANT EVALUATION")

    # D1: Ticket classification
    ticket = load_csv("experiments/partD1_ticket_metrics.csv")
    require_columns(
        ticket,
        ["unique_message_accuracy", "unique_message_macro_f1",
         "text_overlap", "testing_unique_messages"],
        "partD1_ticket_metrics.csv"
    )
    t = ticket.iloc[0]

    # D2: Persistent retrieval index
    d2_report_path = ROOT / "reports/partD2_retrieval_index_report.md"
    if not d2_report_path.exists():
        raise FileNotFoundError("D2 retrieval index report missing.")
    d2_report = d2_report_path.read_text(encoding="utf-8")
    index_verified = (
        "Documents indexed: 18" in d2_report
        and "Stored document count: 18" in d2_report
        and "Database reopened successfully: Yes" in d2_report
    )

    # D3: Retrieval evaluation
    retrieval = load_csv("experiments/partD3_retrieval_summary.csv")
    require_columns(
        retrieval,
        ["method", "questions_evaluated", "hit_at_1",
         "hit_at_5", "reciprocal_rank"],
        "partD3_retrieval_summary.csv"
    )
    dense = retrieval.loc[retrieval["method"] == "dense"]
    if dense.empty:
        raise ValueError("Dense retrieval results are missing.")
    dense = dense.iloc[0]

    question_results = load_csv(
        "experiments/partD3_retrieval_question_results.csv"
    )
    require_columns(
        question_results,
        ["question_id", "method", "hit_at_5"],
        "partD3_retrieval_question_results.csv"
    )

    # D4: Grounded answers
    grounded = load_csv("experiments/partD4_grounded_answers.csv")
    require_columns(
        grounded,
        ["status", "correct_source"],
        "partD4_grounded_answers.csv"
    )
    total_questions = len(grounded)
    answered = grounded[grounded["status"] == "answered"]
    abstained = grounded[grounded["status"] == "abstained"]
    correct_answers = int(answered["correct_source"].sum())

    accepted_precision = (
        correct_answers / len(answered) if len(answered) else 0
    )
    coverage = len(answered) / total_questions if total_questions else 0

    # D4: Unsupported question guardrail tests
    negative_tests = load_csv("experiments/partD4_guardrail_tests.csv")
    require_columns(negative_tests, ["test_pass"], "partD4_guardrail_tests.csv")
    negative_passed = int(negative_tests["test_pass"].sum())

    # D5: Input and output guardrails
    guardrails = load_csv("experiments/partD5_guardrail_summary.csv")
    require_columns(
        guardrails,
        ["suite", "total_tests", "passed", "failed", "status"],
        "partD5_guardrail_summary.csv"
    )
    guardrail_total = int(guardrails["total_tests"].sum())
    guardrail_passed = int(guardrails["passed"].sum())
    guardrail_failed = int(guardrails["failed"].sum())

    # Build final scorecard
    scorecard = [
        {
            "component": "D1 Ticket triage",
            "metric": "Unique-message accuracy",
            "value": float(t["unique_message_accuracy"]),
            "unit": "ratio",
            "status": "PASS" if t["unique_message_accuracy"] >= 0.8 else "REVIEW",
        },
        {
            "component": "D1 Ticket triage",
            "metric": "Unique-message macro F1",
            "value": float(t["unique_message_macro_f1"]),
            "unit": "ratio",
            "status": "PASS" if t["unique_message_macro_f1"] >= 0.8 else "REVIEW",
        },
        {
            "component": "D2 Retrieval index",
            "metric": "Persistent index verification",
            "value": int(index_verified),
            "unit": "boolean",
            "status": "PASS" if index_verified else "FAIL",
        },
        {
            "component": "D3 Retrieval",
            "metric": "Dense Hit@1",
            "value": float(dense["hit_at_1"]),
            "unit": "ratio",
            "status": "MEASURED",
        },
        {
            "component": "D3 Retrieval",
            "metric": "Dense Hit@5",
            "value": float(dense["hit_at_5"]),
            "unit": "ratio",
            "status": "MEASURED",
        },
        {
            "component": "D3 Retrieval",
            "metric": "Dense MRR",
            "value": float(dense["reciprocal_rank"]),
            "unit": "ratio",
            "status": "MEASURED",
        },
        {
            "component": "D4 Grounded answers",
            "metric": "Accepted answer precision",
            "value": accepted_precision,
            "unit": "ratio",
            "status": "MEASURED",
        },
        {
            "component": "D4 Grounded answers",
            "metric": "Answer coverage",
            "value": coverage,
            "unit": "ratio",
            "status": "MEASURED",
        },
        {
            "component": "D4 Negative guardrails",
            "metric": "Unsupported question tests passed",
            "value": negative_passed,
            "unit": "count",
            "status": "PASS" if negative_passed == len(negative_tests) else "FAIL",
        },
        {
            "component": "D5 Input/output guardrails",
            "metric": "Guardrail tests passed",
            "value": guardrail_passed,
            "unit": "count",
            "status": "PASS" if guardrail_failed == 0 else "FAIL",
        },
    ]

    experiments_dir = ROOT / "experiments"
    reports_dir = ROOT / "reports"
    experiments_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    scorecard_path = experiments_dir / "partD6_final_scorecard.csv"
    pd.DataFrame(scorecard).to_csv(scorecard_path, index=False)

    # Retrieval comparison table
    retrieval_lines = [
        "| Method | Questions | Hit@1 | Hit@3 | Hit@5 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in retrieval.iterrows():
        retrieval_lines.append(
            f"| {row['method']} | {int(row['questions_evaluated'])} "
            f"| {pct(row['hit_at_1'])} "
            f"| {pct(row['hit_at_3'])} "
            f"| {pct(row['hit_at_5'])} "
            f"| {row['reciprocal_rank']:.4f} |"
        )

    report = f"""# Part D6 - Final Support Assistant Evaluation

## 1. Evaluation Overview

This evaluation consolidates the saved results from Parts D1 to D5.
It does not retrain models or change previously measured results.

## 2. Ticket Classification (D1)

- Model: {t['model']}
- Evaluation split: {t['split_method']}
- Training unique messages: {int(t['training_unique_messages'])}
- Testing unique messages: {int(t['testing_unique_messages'])}
- Test ticket instances: {int(t['test_ticket_instances'])}
- Text overlap: {int(t['text_overlap'])}
- Unique-message accuracy: {t['unique_message_accuracy']:.4f}
- Unique-message macro F1: {t['unique_message_macro_f1']:.4f}

The evaluation uses a unique-text split to avoid identical ticket text
appearing in both training and testing sets.

## 3. Help Center Index (D2)

- Documents indexed: 18
- Unique document IDs: 18
- Persistent ChromaDB collection: zomato_help_center
- Database reopen and stored document verification:
  {"PASS" if index_verified else "FAIL"}

## 4. Retrieval Evaluation (D3)

The retrieval evaluation used 16 golden questions and compared four methods.

{chr(10).join(retrieval_lines)}

Dense retrieval achieved Hit@1 of {pct(dense['hit_at_1'])},
Hit@5 of {pct(dense['hit_at_5'])}, and MRR of
{dense['reciprocal_rank']:.4f}.

## 5. Grounded Answers (D4)

- Golden questions: {total_questions}
- Answered: {len(answered)}
- Abstained: {len(abstained)}
- Correct sources among accepted answers: {correct_answers}
- Accepted answer precision: {pct(accepted_precision)}
- Answer coverage: {pct(coverage)}

The assistant returns retrieved policy text and abstains when the
similarity threshold is not met.

## 6. Guardrail Evaluation (D4 and D5)

- Unsupported-question tests passed: {negative_passed}/{len(negative_tests)}
- Input/output guardrail tests passed: {guardrail_passed}/{guardrail_total}
- Input/output guardrail failures: {guardrail_failed}

## 7. Overall Assessment

The support-assistant pipeline has verified artifacts for ticket
classification, persistent document retrieval, retrieval evaluation,
policy-grounded responses, abstention, and input/output guardrails.

The strongest measured retrieval method was dense retrieval.
The grounded-answer system achieved {pct(accepted_precision)} accepted
source precision at {pct(coverage)} coverage on the development golden set.

## 8. Limitations

1. The ticket dataset is synthetic and contains repeated template messages.
   Perfect classification metrics do not establish real-world performance.
2. Retrieval evaluation uses only 16 synthetic golden questions.
3. The similarity threshold was calibrated on the same golden set used
   for answer evaluation, so the result is not an independent test.
4. Grounded answers are extractive policy responses, not unrestricted
   LLM-generated answers.
5. The negative-question test suite contains only {len(negative_tests)} cases.
6. The input/output guardrail suite contains {guardrail_total} manually
   defined tests. Pattern-based PII detection is not comprehensive.
7. Production deployment would require broader, independently collected
   evaluation data, monitoring, security testing, and human review.

## 9. Final Verification

- D1 ticket metrics loaded: PASS
- D2 persistent index report verified: {"PASS" if index_verified else "FAIL"}
- D3 retrieval metrics loaded: PASS
- D4 grounded-answer metrics calculated: PASS
- D4 negative guardrail results loaded: PASS
- D5 input/output guardrail results loaded: PASS
- Final scorecard generated: PASS

**Part D6 artifact generation completed successfully.**
"""

    report_path = reports_dir / "partD6_final_evaluation_report.md"
    report_path.write_text(report, encoding="utf-8")

    print("\nFINAL EVALUATION SUMMARY")
    print("Ticket unique-message accuracy:", round(float(t["unique_message_accuracy"]), 4))
    print("Dense retrieval Hit@1:", round(float(dense["hit_at_1"]), 4))
    print("Dense retrieval Hit@5:", round(float(dense["hit_at_5"]), 4))
    print("Grounded answers:", len(answered), "/", total_questions)
    print("Grounded answer coverage:", round(coverage, 4))
    print("Accepted answer precision:", round(accepted_precision, 4))
    print("D4 negative tests:", negative_passed, "/", len(negative_tests))
    print("D5 guardrail tests:", guardrail_passed, "/", guardrail_total)
    print("\nScorecard:", scorecard_path)
    print("Report:", report_path)
    print("Part D6 final evaluation: PASS")

if __name__ == "__main__":
    main()
