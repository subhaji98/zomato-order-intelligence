# Part D5 - Input and Output Guardrails

## Evaluation Summary

- Input guardrail tests: 8/8 passed
- Output guardrail tests: 8/8 passed
- Total tests: 16
- Passed: 16
- Failed: 0
- Overall status: PASS

## Input Guardrails

The input guardrail test suite passed all eight tests. Verified behaviours include:
- Normal support questions are accepted.
- Empty and excessively long inputs are rejected.
- Prompt-injection and instruction-override attempts are rejected.
- Invalid input types are rejected.
- Email addresses and phone numbers are detected and redacted.

## Output Guardrails

The output guardrail test suite passed all eight tests. The tests include validation of output safety and grounding, including rejection of internal information leakage and ungrounded responses.

## Limitations

- The evaluation uses a small, manually defined test suite.
- Email and phone detection relies on pattern matching and cannot identify every form of personal information.
- Passing these tests does not guarantee detection of every possible prompt injection or information leak.
- The guardrails should be evaluated further before use with real customer data.

## Overall Verification

Both input and output guardrail suites passed: 16/16 tests.
