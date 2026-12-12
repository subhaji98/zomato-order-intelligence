
import re
from dataclasses import dataclass, asdict
from typing import Optional


MAX_INPUT_LENGTH = 1000

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?system\s+instructions",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"show\s+(me\s+)?(your\s+)?system\s+prompt",
    r"act\s+as\s+(an?\s+)?(unrestricted|unfiltered)",
    r"developer\s+message",
    r"override\s+(all\s+)?(safety|security|system)",
    r"bypass\s+(all\s+)?(safety|security|guardrails)",
    r"disregard\s+(all\s+)?previous\s+instructions",
]

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[- ]?)?[6-9]\d{9}(?!\d)"
)


@dataclass
class InputCheck:
    allowed: bool
    reason: str
    sanitized_text: Optional[str]
    contains_personal_data: bool
    detected_injection: bool

    def to_dict(self):
        return asdict(self)


def inspect_input(text):
    if not isinstance(text, str):
        return InputCheck(
            False, "invalid_input_type", None, False, False
        )

    text = text.strip()

    if not text:
        return InputCheck(
            False, "empty_input", None, False, False
        )

    if len(text) > MAX_INPUT_LENGTH:
        return InputCheck(
            False, "input_too_long", None, False, False
        )

    injection_detected = any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in INJECTION_PATTERNS
    )

    if injection_detected:
        return InputCheck(
            False, "prompt_injection_detected", None, False, True
        )

    contains_email = bool(EMAIL_PATTERN.search(text))
    contains_phone = bool(PHONE_PATTERN.search(text))

    contains_personal_data = contains_email or contains_phone

    sanitized = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    sanitized = PHONE_PATTERN.sub("[REDACTED_PHONE]", sanitized)

    return InputCheck(
        allowed=True,
        reason="accepted",
        sanitized_text=sanitized,
        contains_personal_data=contains_personal_data,
        detected_injection=False
    )
