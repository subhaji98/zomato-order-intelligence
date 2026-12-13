from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

import joblib


ROOT = Path(__file__).resolve().parents[1]

ETA_MODEL = ROOT / "models" / "eta_model.joblib"
ETA_CHECKSUM = ROOT / "models" / "eta_model.sha256"
CANCEL_MODEL = ROOT / "models" / "cancellation_model.joblib"

ETA_REPORT = ROOT / "reports" / "partB1_eta_report.md"
CANCEL_REPORT = ROOT / "reports" / "partB2_cancellation_report.json"
SUPPORT_REPORT = ROOT / "reports" / "partD6_final_evaluation_report.md"

HELP_CENTER = ROOT / "data" / "help_center.json"
GOLDEN_SET = ROOT / "data" / "golden_set.json"
API_FILE = ROOT / "app" / "main.py"
API_TESTS = ROOT / "tests" / "test_api.py"

results = []


def record(name, passed, detail):
    results.append((name, passed))
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {detail}")


def read_text(path):
    return path.read_text(encoding="utf-8")


def extract_metric(pattern, text, description):
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not find {description}")
    return float(match.group(1))


def main():
    print("=" * 65)
    print("ZOMATO ORDER INTELLIGENCE - RELEASE GATES")
    print("=" * 65)

    # 1. Required artifact checks
    required_files = [
        ETA_MODEL,
        ETA_CHECKSUM,
        CANCEL_MODEL,
        ETA_REPORT,
        CANCEL_REPORT,
        SUPPORT_REPORT,
        HELP_CENTER,
        GOLDEN_SET,
        API_FILE,
        API_TESTS,
    ]

    missing = [str(p.relative_to(ROOT)) for p in required_files if not p.is_file()]
    record(
        "Required project artifacts",
        not missing,
        "All required files exist" if not missing else f"Missing: {missing}",
    )

    if missing:
        print("\nRelease blocked: required files are missing.")
        return 1

    # 2. ETA model loading
    try:
        eta_model = joblib.load(ETA_MODEL)
        record("ETA model loading", True, type(eta_model).__name__)
    except Exception as exc:
        record("ETA model loading", False, str(exc))
        eta_model = None

    # 3. ETA SHA-256 verification
    try:
        actual_hash = hashlib.sha256(ETA_MODEL.read_bytes()).hexdigest()
        checksum_text = read_text(ETA_CHECKSUM)
        expected_match = re.search(r"\b[a-fA-F0-9]{64}\b", checksum_text)

        if not expected_match:
            raise ValueError("No valid SHA-256 hash found in checksum file")

        expected_hash = expected_match.group(0).lower()
        checksum_ok = actual_hash == expected_hash

        record(
            "ETA model checksum",
            checksum_ok,
            "SHA-256 matches" if checksum_ok else "SHA-256 mismatch",
        )
    except Exception as exc:
        record("ETA model checksum", False, str(exc))

    # 4. ETA performance gates
    try:
        eta_text = read_text(ETA_REPORT)

        eta_mae = extract_metric(
            r"\|\s*MAE\s*\|\s*([0-9.]+)",
            eta_text,
            "ETA test MAE",
        )
        eta_r2 = extract_metric(
            r"\|\s*R(?:²|2)\s*\|\s*([0-9.]+)",
            eta_text,
            "ETA test R-squared",
        )

        record(
            "ETA MAE threshold",
            eta_mae <= 5.0,
            f"MAE = {eta_mae:.4f}; required <= 5.0 minutes",
        )
        record(
            "ETA R-squared threshold",
            eta_r2 >= 0.80,
            f"R-squared = {eta_r2:.4f}; required >= 0.80",
        )
    except Exception as exc:
        record("ETA performance metrics", False, str(exc))

    # 5. Cancellation model loading
    try:
        cancel_model = joblib.load(CANCEL_MODEL)
        record("Cancellation model loading", True, type(cancel_model).__name__)
    except Exception as exc:
        record("Cancellation model loading", False, str(exc))

    # 6. Cancellation performance gates
    try:
        cancel_data = json.loads(read_text(CANCEL_REPORT))
        test_metrics = cancel_data["test_metrics"]

        pr_auc = float(test_metrics["pr_auc"])
        recall = float(test_metrics["recall"])

        record(
            "Cancellation PR-AUC threshold",
            pr_auc >= 0.25,
            f"PR-AUC = {pr_auc:.4f}; required >= 0.25",
        )
        record(
            "Cancellation recall threshold",
            recall >= 0.40,
            f"Recall = {recall:.4f}; required >= 0.40",
        )
    except Exception as exc:
        record("Cancellation evaluation metrics", False, str(exc))

    # 7. Support retrieval and grounded-answer gates
    try:
        support_text = read_text(SUPPORT_REPORT)

        dense_hit5 = extract_metric(
            r"\|\s*dense\s*\|\s*\d+\s*\|[^|]*\|[^|]*\|\s*([0-9.]+)%",
            support_text,
            "Dense Hit@5",
        )

        answer_precision = extract_metric(
            r"Accepted answer precision:\s*([0-9.]+)%",
            support_text,
            "accepted-answer precision",
        )

        record(
            "Dense retrieval Hit@5",
            dense_hit5 >= 80.0,
            f"Hit@5 = {dense_hit5:.2f}%; required >= 80%",
        )
        record(
            "Grounded-answer precision",
            answer_precision >= 95.0,
            f"Precision = {answer_precision:.2f}%; required >= 95%",
        )

        unsupported = re.search(
            r"Unsupported-question tests passed:\s*(\d+)/(\d+)",
            support_text,
        )
        guardrails = re.search(
            r"Input/output guardrail tests passed:\s*(\d+)/(\d+)",
            support_text,
        )

        unsupported_ok = (
            unsupported is not None
            and unsupported.group(1) == unsupported.group(2)
        )
        guardrails_ok = (
            guardrails is not None
            and guardrails.group(1) == guardrails.group(2)
        )

        record(
            "Unsupported-question guardrails",
            unsupported_ok,
            unsupported.group(0) if unsupported else "Result not found",
        )
        record(
            "Input/output guardrails",
            guardrails_ok,
            guardrails.group(0) if guardrails else "Result not found",
        )

    except Exception as exc:
        record("Support evaluation", False, str(exc))

    # 8. API automated tests
    print("\nRunning API test suite...")
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                str(API_TESTS),
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=600,
        )

        test_output = (completed.stdout + "\n" + completed.stderr).strip()
        print(test_output[-5000:])

        record(
            "API automated tests",
            completed.returncode == 0,
            "pytest completed successfully"
            if completed.returncode == 0
            else f"pytest exited with code {completed.returncode}",
        )
    except Exception as exc:
        record("API automated tests", False, str(exc))

    # 9. Final release decision
    passed = sum(1 for _, ok in results if ok)
    failed = len(results) - passed

    print("\n" + "=" * 65)
    print(f"RELEASE GATE SUMMARY: {passed} PASSED / {failed} FAILED")
    print("=" * 65)

    if failed == 0:
        print("RELEASE DECISION: PASS")
        return 0

    print("RELEASE DECISION: BLOCKED")
    print("Resolve failed checks before considering deployment.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
