# Part E1 - FastAPI Automated Test Report

## Test execution

- Test framework: pytest 9.2.0
- Python version: 3.14.0
- Test file: tests/test_api.py
- Total tests: 8
- Passed: 8
- Failed: 0
- Result: PASS

## Test coverage

| Test | Result |
|---|---|
| Root endpoint | PASS |
| Health endpoint | PASS |
| Model information endpoint | PASS |
| ETA prediction | PASS |
| Cancellation-risk prediction | PASS |
| Grounded support answer | PASS |
| Prompt-injection rejection | PASS |
| Invalid order validation | PASS |

## Notes

All eight automated API tests passed.

One PytestRemovedIn10Warning was emitted by the installed AnyIO pytest plugin. It did not affect test execution or results.

## Conclusion

The FastAPI application passed its current automated functional and input-validation tests.

## Part E2 - Docker Deployment Verification

Date: 2026-12-12

### Docker Build
- Image: zomato-order-intelligence:1.0
- Build status: SUCCESS
- Image disk usage: 9.87 GB
- Image content size: 3.34 GB

### Container
- Container name: zomato-api
- Port mapping: 8000:8000
- FastAPI startup: SUCCESS
- Health endpoint: PASS
- Models loaded: True
- Support documents loaded: 18

### API Functional Tests

| Endpoint | Model / Component | Result | Status |
|---|---|---|---|
| POST /predict/eta | XGBRegressor | 51.37 minutes | PASS |
| POST /predict/cancel-risk | Logistic Regression | 32.65% probability | PASS |
| POST /support/ask | Grounded RAG assistant | ZPOL-PY-01 retrieved | PASS |

### Support Guardrail Verification
- Similarity score: 0.506
- Acceptance threshold: 0.48
- Grounded answer: True
- Input personal data detected: False
- Output personal data detected: False
- Output guardrail: accepted_grounded_answer

### Limitations
- Docker image includes NVIDIA CUDA dependencies despite CPU-only model inference requirements.
- Image size optimization remains a follow-up task.
- Hugging Face model download currently uses unauthenticated access.

### Conclusion
The FastAPI application, ETA model, cancellation-risk model, and support assistant were successfully deployed and functionally tested inside the Docker container.

