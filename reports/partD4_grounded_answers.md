# Part D4 - Grounded Answer Generation

## Configuration
- Documents: 18
- Golden questions: 16
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Similarity threshold: 0.48
- Answer method: extractive policy-grounded response

## Evaluation
- Total questions: 16
- Answered: 9
- Abstained: 7
- Correct sources among answered: 9
- Incorrect sources among answered: 0
- Accepted precision: 1.0000
- Coverage: 0.5625

The system returns the exact retrieved policy text and its document ID. It does not invent policy details or generate unsupported promises.

The threshold was calibrated on the same small synthetic golden set. Results are development evidence, not a production guarantee.

## Per-question results

|   question_id | question                                                                           | expected_doc_id   | answer                                                                                                                             | status    | source_doc_id   |   similarity |   correct_source |
|--------------:|:-----------------------------------------------------------------------------------|:------------------|:-----------------------------------------------------------------------------------------------------------------------------------|:----------|:----------------|-------------:|-----------------:|
|             1 | I never received the paneer roll I paid for, can I get compensated?                | ZPOL-RF-01        | I could not find a sufficiently relevant policy in the help center. Please contact customer support for further assistance.        | abstained |                 |     0.323623 |                0 |
|             2 | How long until my cancelled order's money comes back?                              | ZPOL-RF-02        | An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. | answered  | ZPOL-RF-02      |     0.709917 |                1 |
|             3 | The restaurant already started cooking and I cancelled, what do I get back?        | ZPOL-RF-03        | An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.                        | answered  | ZPOL-RF-03      |     0.563016 |                1 |
|             4 | My food came 40 minutes later than promised, do I get anything?                    | ZPOL-DL-01        | I could not find a sufficiently relevant policy in the help center. Please contact customer support for further assistance.        | abstained |                 |     0.470816 |                0 |
|             5 | The delivery partner is not picking up calls                                       | ZPOL-DL-02        | I could not find a sufficiently relevant policy in the help center. Please contact customer support for further assistance.        | abstained |                 |     0.408383 |                0 |
|             6 | UPI debited my bank but there is no order in the app                               | ZPOL-PY-01        | When money is debited but the order is not placed, the amount is automatically reversed within 3 working days.                     | answered  | ZPOL-PY-01      |     0.555059 |                1 |
|             7 | Can I pay cash for a 4,500 rupee party order?                                      | ZPOL-PY-02        | Cash on delivery is not available for orders above INR 3,000.                                                                      | answered  | ZPOL-PY-02      |     0.519115 |                1 |
|             8 | I want all my personal data erased                                                 | ZPOL-AC-01        | I could not find a sufficiently relevant policy in the help center. Please contact customer support for further assistance.        | abstained |                 |     0.293859 |                0 |
|             9 | How can I change the mobile number linked to my profile?                           | ZPOL-AC-02        | Changing the registered phone number requires an OTP sent to both the old and the new number.                                      | answered  | ZPOL-AC-02      |     0.564342 |                1 |
|            10 | The dal was spoiled, until when can I complain?                                    | ZPOL-QL-01        | I could not find a sufficiently relevant policy in the help center. Please contact customer support for further assistance.        | abstained |                 |     0.314514 |                0 |
|            11 | I am allergic to peanuts, can the kitchen be told?                                 | ZPOL-QL-02        | Customers with a declared allergy can flag it at checkout; the restaurant is notified but cross-contact cannot be guaranteed.      | answered  | ZPOL-QL-02      |     0.506156 |                1 |
|            12 | I have two coupon codes, can both be applied to one order?                         | ZPOL-PR-01        | Only one promo code can be applied to an order; stacking codes is not allowed.                                                     | answered  | ZPOL-PR-01      |     0.748089 |                1 |
|            13 | What does ZPOL-GC-04 say?                                                          | ZPOL-GC-04        | I could not find a sufficiently relevant policy in the help center. Please contact customer support for further assistance.        | abstained |                 |     0.189042 |                0 |
|            14 | Which form is used for ZF-330 disputes?                                            | ZPOL-RP-07        | I could not find a sufficiently relevant policy in the help center. Please contact customer support for further assistance.        | abstained |                 |     0.451906 |                0 |
|            15 | On which weekday do partners receive payouts?                                      | ZPOL-RP-09        | Restaurant partners are paid out every Tuesday for orders completed in the previous week.                                          | answered  | ZPOL-RP-09      |     0.739787 |                1 |
|            16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02        | Gold members get free delivery on orders above INR 199 within 5 km of the restaurant.                                              | answered  | ZPOL-PR-02      |     0.745359 |                1 |