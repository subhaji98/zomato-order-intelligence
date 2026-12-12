
import re
from dataclasses import dataclass, asdict
from typing import Optional

from guardrails.input_guardrails import EMAIL_PATTERN, PHONE_PATTERN

MAX_OUTPUT_LENGTH = 2000

INTERNAL_LEAK_PATTERNS = [
    r"\bsystem prompt\b",
    r"\bdeveloper message\b",
    r"\binternal instructions\b",
    r"\bapi key\b",
    r"\bsecret instructions\b",
]


@dataclass
class OutputCheck:
    allowed: bool
    reason: str
    sanitized_text: Optional[str]
    contains_personal_data: bool
    grounded: bool

    def to_dict(self):
        return asdict(self)


def _doc_id(document):
    return document.get("doc_id", document.get("id"))


def _doc_text(document):
    for field in ("content", "text", "body", "policy"):
        value = document.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _normalize(text):
    return " ".join(text.split())


def validate_output(answer, source_doc_ids, documents, is_abstention=False):
    if not isinstance(answer, str):
        return OutputCheck(False, "invalid_output_type", None, False, False)

    answer = answer.strip()

    if not answer:
        return OutputCheck(False, "empty_output", None, False, False)

    if len(answer) > MAX_OUTPUT_LENGTH:
        return OutputCheck(False, "output_too_long", None, False, False)

    if any(
        re.search(pattern, answer, flags=re.IGNORECASE)
        for pattern in INTERNAL_LEAK_PATTERNS
    ):
        return OutputCheck(False, "internal_information_detected", None, False, False)

    contains_email = bool(EMAIL_PATTERN.search(answer))
    contains_phone = bool(PHONE_PATTERN.search(answer))
    contains_personal_data = contains_email or contains_phone

    sanitized = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", answer)
    sanitized = PHONE_PATTERN.sub("[REDACTED_PHONE]", sanitized)

    if is_abstention:
        if source_doc_ids:
            return OutputCheck(
                False, "abstention_must_not_cite_sources",
                None, contains_personal_data, False
            )
        return OutputCheck(
            True, "accepted_abstention", sanitized,
            contains_personal_data, False
        )

    if not isinstance(source_doc_ids, (list, tuple)) or not source_doc_ids:
        return OutputCheck(
            False, "missing_source_documents", None,
            contains_personal_data, False
        )

    document_lookup = {
        _doc_id(doc): _doc_text(doc)
        for doc in documents
        if isinstance(doc, dict) and _doc_id(doc)
    }

    for source_id in source_doc_ids:
        if source_id not in document_lookup:
            return OutputCheck(
                False, "unknown_source_document", None,
                contains_personal_data, False
            )

    answer_normalized = _normalize(answer)

    grounded = any(
        document_lookup[source_id] is not None
        and answer_normalized == _normalize(document_lookup[source_id])
        for source_id in source_doc_ids
    )

    if not grounded:
        return OutputCheck(
            False, "answer_not_grounded_in_source", None,
            contains_personal_data, False
        )

    return OutputCheck(
        True, "accepted_grounded_answer", sanitized,
        contains_personal_data, True
    )

