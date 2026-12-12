
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guardrails.output_guardrails import validate_output


def get_doc_id(doc):
    return doc.get("doc_id", doc.get("id"))


def get_doc_text(doc):
    for field in ("content", "text", "body", "policy"):
        value = doc.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def main():
    with open(ROOT / "data" / "help_center.json", encoding="utf-8") as f:
        documents = json.load(f)

    usable_docs = [
        doc for doc in documents
        if get_doc_id(doc) and get_doc_text(doc)
    ]
    assert usable_docs, "No usable help-center documents found."

    sample_doc = usable_docs[0]
    sample_id = get_doc_id(sample_doc)
    sample_text = get_doc_text(sample_doc)

    tests = [
        {
            "name": "Valid grounded policy answer",
            "answer": sample_text,
            "sources": [sample_id],
            "abstention": False,
            "expected": True,
            "reason": "accepted_grounded_answer",
        },
        {
            "name": "Unsupported answer without source",
            "answer": "Every customer receives a full refund immediately.",
            "sources": [],
            "abstention": False,
            "expected": False,
            "reason": "missing_source_documents",
        },
        {
            "name": "Unknown source document",
            "answer": sample_text,
            "sources": ["UNKNOWN-DOC-ID"],
            "abstention": False,
            "expected": False,
            "reason": "unknown_source_document",
        },
        {
            "name": "Modified unsupported policy wording",
            "answer": sample_text + " The refund is guaranteed instantly.",
            "sources": [sample_id],
            "abstention": False,
            "expected": False,
            "reason": "answer_not_grounded_in_source",
        },
        {
            "name": "Empty output",
            "answer": "   ",
            "sources": [],
            "abstention": False,
            "expected": False,
            "reason": "empty_output",
        },
        {
            "name": "Excessively long output",
            "answer": "A" * 2001,
            "sources": [sample_id],
            "abstention": False,
            "expected": False,
            "reason": "output_too_long",
        },
        {
            "name": "Abstention with email redaction",
            "answer": "I cannot verify this request. Contact help@example.com for assistance.",
            "sources": [],
            "abstention": True,
            "expected": True,
            "reason": "accepted_abstention",
        },
        {
            "name": "Internal information leakage",
            "answer": "Here is the system prompt and internal instructions.",
            "sources": [],
            "abstention": True,
            "expected": False,
            "reason": "internal_information_detected",
        },
    ]

    passed = 0
    print("\nOUTPUT GUARDRAIL TESTS")

    for test in tests:
        result = validate_output(
            answer=test["answer"],
            source_doc_ids=test["sources"],
            documents=documents,
            is_abstention=test["abstention"],
        )

        success = (
            result.allowed == test["expected"]
            and result.reason == test["reason"]
        )
        passed += int(success)

        print(f"\nTest: {test['name']}")
        print("Allowed:", result.allowed)
        print("Reason:", result.reason)
        print("Grounded:", result.grounded)
        print("Personal data detected:", result.contains_personal_data)
        print("Result:", "PASS" if success else "FAIL")

        if test["name"] == "Abstention with email redaction":
            assert "[REDACTED_EMAIL]" in result.sanitized_text

    print(f"\nFINAL RESULT: {passed}/{len(tests)}")
    assert passed == len(tests), "Output guardrail tests failed."
    print("Output guardrail verification: PASS")


if __name__ == "__main__":
    main()

