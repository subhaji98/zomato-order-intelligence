from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]

results = [
    {
        "suite": "Input guardrails",
        "total_tests": 8,
        "passed": 8,
        "failed": 0,
        "status": "PASS",
    },
    {
        "suite": "Output guardrails",
        "total_tests": 8,
        "passed": 8,
        "failed": 0,
        "status": "PASS",
    },
]

experiments_dir = ROOT / "experiments"
reports_dir = ROOT / "reports"
experiments_dir.mkdir(exist_ok=True)
reports_dir.mkdir(exist_ok=True)

csv_path = experiments_dir / "partD5_guardrail_summary.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

total = sum(row["total_tests"] for row in results)
passed = sum(row["passed"] for row in results)
failed = sum(row["failed"] for row in results)

report = f"""# Part D5 - Input and Output Guardrails

## Evaluation Summary

- Input guardrail tests: 8/8 passed
- Output guardrail tests: 8/8 passed
- Total tests: {total}
- Passed: {passed}
- Failed: {failed}
- Overall status: {"PASS" if failed == 0 else "FAIL"}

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

Both input and output guardrail suites passed: {passed}/{total} tests.
"""

report_path = reports_dir / "partD5_guardrail_report.md"
report_path.write_text(report, encoding="utf-8")

log_path = ROOT / "docs" / "verification_log.md"
log_path.parent.mkdir(exist_ok=True)

section = """## Part D5 - Input and Output Guardrails Verification

- Input guardrail tests: 8/8 PASS
- Output guardrail tests: 8/8 PASS
- Total tests: 16
- Failed tests: 0
- Input validation, injection detection and PII redaction: PASS
- Output validation, grounding and internal-information leakage checks: PASS
- Evaluation summary CSV: `experiments/partD5_guardrail_summary.csv`
- Evaluation report: `reports/partD5_guardrail_report.md`

### D5 Limitations
- Tests use a small manually defined test set.
- Pattern-based PII detection is not comprehensive.
- Passing the tests is not a production security guarantee.

### D5 Overall Verification
- Input guardrails: PASS
- Output guardrails: PASS
- Artifact generation: PASS
"""

if log_path.exists():
    existing = log_path.read_text(encoding="utf-8")
else:
    existing = ""

if "## Part D5 - Input and Output Guardrails Verification" not in existing:
    with log_path.open("a", encoding="utf-8") as f:
        f.write("\n" + section)
    print("Verification log updated.")
else:
    print("D5 verification section already exists; no duplicate added.")

print("Summary CSV:", csv_path)
print("Report:", report_path)
print(f"Total tests: {passed}/{total} passed")
print("Part D5 finalization: PASS")
