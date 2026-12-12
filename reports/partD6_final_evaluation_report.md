# Part D6 - Final Support Assistant Evaluation

## 1. Evaluation Overview

This evaluation consolidates the saved results from Parts D1 to D5.
It does not retrain models or change previously measured results.

## 2. Ticket Classification (D1)

- Model: TF-IDF + Logistic Regression
- Evaluation split: unique_text_stratified
- Training unique messages: 137
- Testing unique messages: 35
- Test ticket instances: 115
- Text overlap: 0
- Unique-message accuracy: 1.0000
- Unique-message macro F1: 1.0000

The evaluation uses a unique-text split to avoid identical ticket text
appearing in both training and testing sets.

## 3. Help Center Index (D2)

- Documents indexed: 18
- Unique document IDs: 18
- Persistent ChromaDB collection: zomato_help_center
- Database reopen and stored document verification:
  PASS

## 4. Retrieval Evaluation (D3)

The retrieval evaluation used 16 golden questions and compared four methods.

| Method | Questions | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---:|---:|---:|---:|---:|
| bm25 | 16 | 37.50% | 68.75% | 68.75% | 0.5496 |
| cross_encoder_rerank | 16 | 75.00% | 81.25% | 81.25% | 0.7960 |
| dense | 16 | 81.25% | 87.50% | 93.75% | 0.8529 |
| hybrid_rrf | 16 | 56.25% | 68.75% | 87.50% | 0.6814 |

Dense retrieval achieved Hit@1 of 81.25%,
Hit@5 of 93.75%, and MRR of
0.8529.

## 5. Grounded Answers (D4)

- Golden questions: 16
- Answered: 9
- Abstained: 7
- Correct sources among accepted answers: 9
- Accepted answer precision: 100.00%
- Answer coverage: 56.25%

The assistant returns retrieved policy text and abstains when the
similarity threshold is not met.

## 6. Guardrail Evaluation (D4 and D5)

- Unsupported-question tests passed: 5/5
- Input/output guardrail tests passed: 16/16
- Input/output guardrail failures: 0

## 7. Overall Assessment

The support-assistant pipeline has verified artifacts for ticket
classification, persistent document retrieval, retrieval evaluation,
policy-grounded responses, abstention, and input/output guardrails.

The strongest measured retrieval method was dense retrieval.
The grounded-answer system achieved 100.00% accepted
source precision at 56.25% coverage on the development golden set.

## 8. Limitations

1. The ticket dataset is synthetic and contains repeated template messages.
   Perfect classification metrics do not establish real-world performance.
2. Retrieval evaluation uses only 16 synthetic golden questions.
3. The similarity threshold was calibrated on the same golden set used
   for answer evaluation, so the result is not an independent test.
4. Grounded answers are extractive policy responses, not unrestricted
   LLM-generated answers.
5. The negative-question test suite contains only 5 cases.
6. The input/output guardrail suite contains 16 manually
   defined tests. Pattern-based PII detection is not comprehensive.
7. Production deployment would require broader, independently collected
   evaluation data, monitoring, security testing, and human review.

## 9. Final Verification

- D1 ticket metrics loaded: PASS
- D2 persistent index report verified: PASS
- D3 retrieval metrics loaded: PASS
- D4 grounded-answer metrics calculated: PASS
- D4 negative guardrail results loaded: PASS
- D5 input/output guardrail results loaded: PASS
- Final scorecard generated: PASS

**Part D6 artifact generation completed successfully.**
