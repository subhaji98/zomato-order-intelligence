# Part D4 - Similarity Guardrail Calibration

- Documents: 18
- Golden questions: 16
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Correct top-1 predictions: 13/16
- Selected candidate threshold: 0.48
- Accepted questions at selected threshold: 9
- Correct accepted answers: 9
- False accepts: 0
- Accepted precision: 1.0000
- Coverage: 0.5625
- Selection reason: Highest coverage among thresholds with no false accepts on the golden set.

This threshold is calibrated on the small synthetic golden set. It is a development estimate, not a production guarantee.

## Similarity results

|   question_id | question                                                                           | expected_doc_id   | predicted_doc_id   |   top1_similarity |   correct_top1 |
|--------------:|:-----------------------------------------------------------------------------------|:------------------|:-------------------|------------------:|---------------:|
|             1 | I never received the paneer roll I paid for, can I get compensated?                | ZPOL-RF-01        | ZPOL-RF-01         |          0.323623 |              1 |
|             2 | How long until my cancelled order's money comes back?                              | ZPOL-RF-02        | ZPOL-RF-02         |          0.709917 |              1 |
|             3 | The restaurant already started cooking and I cancelled, what do I get back?        | ZPOL-RF-03        | ZPOL-RF-03         |          0.563016 |              1 |
|             4 | My food came 40 minutes later than promised, do I get anything?                    | ZPOL-DL-01        | ZPOL-RF-03         |          0.470816 |              0 |
|             5 | The delivery partner is not picking up calls                                       | ZPOL-DL-02        | ZPOL-PY-02         |          0.408383 |              0 |
|             6 | UPI debited my bank but there is no order in the app                               | ZPOL-PY-01        | ZPOL-PY-01         |          0.555059 |              1 |
|             7 | Can I pay cash for a 4,500 rupee party order?                                      | ZPOL-PY-02        | ZPOL-PY-02         |          0.519115 |              1 |
|             8 | I want all my personal data erased                                                 | ZPOL-AC-01        | ZPOL-AC-01         |          0.293859 |              1 |
|             9 | How can I change the mobile number linked to my profile?                           | ZPOL-AC-02        | ZPOL-AC-02         |          0.564342 |              1 |
|            10 | The dal was spoiled, until when can I complain?                                    | ZPOL-QL-01        | ZPOL-QL-01         |          0.314514 |              1 |
|            11 | I am allergic to peanuts, can the kitchen be told?                                 | ZPOL-QL-02        | ZPOL-QL-02         |          0.506156 |              1 |
|            12 | I have two coupon codes, can both be applied to one order?                         | ZPOL-PR-01        | ZPOL-PR-01         |          0.748089 |              1 |
|            13 | What does ZPOL-GC-04 say?                                                          | ZPOL-GC-04        | ZPOL-RP-07         |          0.189042 |              0 |
|            14 | Which form is used for ZF-330 disputes?                                            | ZPOL-RP-07        | ZPOL-RP-07         |          0.451906 |              1 |
|            15 | On which weekday do partners receive payouts?                                      | ZPOL-RP-09        | ZPOL-RP-09         |          0.739787 |              1 |
|            16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02        | ZPOL-PR-02         |          0.745359 |              1 |

## Threshold sweep

|   threshold |   accepted |   correct_answers |   false_accepts |   accepted_precision |   coverage |
|------------:|-----------:|------------------:|----------------:|---------------------:|-----------:|
|        0.2  |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.21 |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.22 |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.23 |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.24 |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.25 |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.26 |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.27 |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.28 |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.29 |         15 |                13 |               2 |             0.866667 |     0.9375 |
|        0.3  |         14 |                12 |               2 |             0.857143 |     0.875  |
|        0.31 |         14 |                12 |               2 |             0.857143 |     0.875  |
|        0.32 |         13 |                11 |               2 |             0.846154 |     0.8125 |
|        0.33 |         12 |                10 |               2 |             0.833333 |     0.75   |
|        0.34 |         12 |                10 |               2 |             0.833333 |     0.75   |
|        0.35 |         12 |                10 |               2 |             0.833333 |     0.75   |
|        0.36 |         12 |                10 |               2 |             0.833333 |     0.75   |
|        0.37 |         12 |                10 |               2 |             0.833333 |     0.75   |
|        0.38 |         12 |                10 |               2 |             0.833333 |     0.75   |
|        0.39 |         12 |                10 |               2 |             0.833333 |     0.75   |
|        0.4  |         12 |                10 |               2 |             0.833333 |     0.75   |
|        0.41 |         11 |                10 |               1 |             0.909091 |     0.6875 |
|        0.42 |         11 |                10 |               1 |             0.909091 |     0.6875 |
|        0.43 |         11 |                10 |               1 |             0.909091 |     0.6875 |
|        0.44 |         11 |                10 |               1 |             0.909091 |     0.6875 |
|        0.45 |         11 |                10 |               1 |             0.909091 |     0.6875 |
|        0.46 |         10 |                 9 |               1 |             0.9      |     0.625  |
|        0.47 |         10 |                 9 |               1 |             0.9      |     0.625  |
|        0.48 |          9 |                 9 |               0 |             1        |     0.5625 |
|        0.49 |          9 |                 9 |               0 |             1        |     0.5625 |
|        0.5  |          9 |                 9 |               0 |             1        |     0.5625 |
|        0.51 |          8 |                 8 |               0 |             1        |     0.5    |
|        0.52 |          7 |                 7 |               0 |             1        |     0.4375 |
|        0.53 |          7 |                 7 |               0 |             1        |     0.4375 |
|        0.54 |          7 |                 7 |               0 |             1        |     0.4375 |
|        0.55 |          7 |                 7 |               0 |             1        |     0.4375 |
|        0.56 |          6 |                 6 |               0 |             1        |     0.375  |
|        0.57 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.58 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.59 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.6  |          4 |                 4 |               0 |             1        |     0.25   |
|        0.61 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.62 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.63 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.64 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.65 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.66 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.67 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.68 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.69 |          4 |                 4 |               0 |             1        |     0.25   |
|        0.7  |          4 |                 4 |               0 |             1        |     0.25   |
|        0.71 |          3 |                 3 |               0 |             1        |     0.1875 |
|        0.72 |          3 |                 3 |               0 |             1        |     0.1875 |
|        0.73 |          3 |                 3 |               0 |             1        |     0.1875 |
|        0.74 |          2 |                 2 |               0 |             1        |     0.125  |
|        0.75 |          0 |                 0 |               0 |             0        |     0      |
|        0.76 |          0 |                 0 |               0 |             0        |     0      |
|        0.77 |          0 |                 0 |               0 |             0        |     0      |
|        0.78 |          0 |                 0 |               0 |             0        |     0      |
|        0.79 |          0 |                 0 |               0 |             0        |     0      |
|        0.8  |          0 |                 0 |               0 |             0        |     0      |
|        0.81 |          0 |                 0 |               0 |             0        |     0      |