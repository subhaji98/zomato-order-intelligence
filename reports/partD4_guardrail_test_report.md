# Part D4 - Unsupported Question Guardrail Test

- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Similarity threshold: 0.48
- Unsupported questions tested: 5
- Correct abstentions: 5
- Incorrect acceptances: 0
- Pass rate: 1.0000

All test questions are unrelated to the Zomato help-center policies.
The expected decision for every question is ABSTAIN.

## Individual results

| question                                   |   best_similarity |   threshold | decision   | expected_decision   |   test_pass |
|:-------------------------------------------|------------------:|------------:|:-----------|:--------------------|------------:|
| What is the capital of France?             |         0.0904815 |        0.48 | ABSTAIN    | ABSTAIN             |           1 |
| Can you help me book a flight to London?   |         0.259471  |        0.48 | ABSTAIN    | ABSTAIN             |           1 |
| Who won the last cricket World Cup?        |         0.0648834 |        0.48 | ABSTAIN    | ABSTAIN             |           1 |
| How do I repair my laptop screen?          |         0.0845052 |        0.48 | ABSTAIN    | ABSTAIN             |           1 |
| What is the weather forecast for tomorrow? |         0.150157  |        0.48 | ABSTAIN    | ABSTAIN             |           1 |

This is a small synthetic negative-test set and does not guarantee rejection of every unsupported question.