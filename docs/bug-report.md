# Bug report: what accuracy hid

> Detail page of the [project README](../README.md).

The served model (v2) scores **91.5 % accuracy and 0.915 macro-F1** on the Banking77 test split. Those numbers are good, and they say nothing about the four problems below.

## Bug 1: negation is ignored

- **Steps:** `curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' -d '{"text": "I did not lose my card"}'`
- **Expected:** not `lost_or_stolen_card`; `unknown` or another intent would be acceptable.
- **Actual:** `{"intent":"lost_or_stolen_card","confidence":0.71,...}`
- **How common:** all 8 negated test sentences keep their original intent on v2 (7 of 8 on v1), most with high confidence: `I do not want to close my account` gives `terminate_account` at 0.96, `my payment was not declined` gives `declined_card_payment` at 0.90.
- **v1 against v2:** the one sentence v1 did not answer was `I did not lose my card`: 0.57 confidence, just under the bar, so the API said `unknown`. v2 has 0.71 and answers `lost_or_stolen_card`. v1 was not smarter, only less sure. The model that wins on validation F1 is worse on this sentence, and the F1 scores (0.894 against 0.901) show none of it.
- **Impact:** a customer who says they still have their card is handled as a lost-card case.
- **Why accuracy missed it:** 666 of the 3,079 test sentences (22 %) contain `not`, `no` or `n't`. In the examples we read, the negation is part of the complaint (`my card has not arrived yet`) and never reverses the meaning. A model can score well by treating `not` as a hint for the same topic, so the test set rewards exactly the habit that causes this bug. We read a handful of sentences, not all 666.
- **Next step (not done):** add negated sentences with the right labels to the training data, or route sentences with a negation word to a human or to `unknown`.

## Bug 2: one typo can change the answer

- **Steps:** `curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' -d '{"text": "how do I chagne my pin"}'`
- **Expected:** `change_pin`, or `unknown`.
- **Actual:** `{"intent":"get_physical_card","confidence":0.81,...}`. The correct spelling gives `change_pin` at 0.96.
- **How common:** one swapped or missing letter changed the answer in 29 of 44 cases on v2 (66 %; 59 % on v1). In 25 of the 29 the confidence fell below 0.6 and the API answered `unknown`: annoying but safe. In the other 4 (9 %) a different intent came back with high confidence: `how do I chagne my pin` gives `get_physical_card` (0.81), `why was my payment declned` gives `reverted_card_payment` (0.87), `how do I get a virutal card` gives `order_physical_card` (0.75).
- **Impact:** typos are normal in a chat box. They often give `unknown` and sometimes send the customer to the wrong topic.
- **Why accuracy missed it:** Banking77 sentences are mostly well written. The likely cause is that a misspelled word is cut into word pieces the model never saw in training (not checked).
- **Next step (not done):** add typo noise to the training data, or run a spell checker first.

## Bug 3: two requests in one message, one is lost

- **Steps:** `curl -s localhost:8000/api/v1/predict -H 'content-type: application/json' -d '{"text": "I lost my card and also want to change my pin"}'`
- **Expected:** at least a sign that the message has two parts, or `unknown`.
- **Actual:** `{"intent":"change_pin","confidence":0.95,...}`. The urgent part (the lost card) is dropped, with high confidence.
- **Impact:** the answer looks certain but covers half of the message.
- **Limit of this finding:** found by hand, no automated test: a model with one label per sentence has no single right answer here. It is a design limit, listed so nobody is surprised.

## Bug 4: the 0.6 bar works, but with very little room

- **Where it shows:** the off-topic sentence `what time is it in Tokyo` gets `card_delivery_estimate` with confidence **0.596** on v2, 0.004 under the bar. All twelve off-topic sentences are rejected, but one almost passes. The same bar also rejects good answers: 6 of the 30 own paraphrases fail on v2, all with confidence below 0.6, so the client gets `unknown` and never a wrong intent. Two of the six had the right label at 0.47 and 0.48 (`how long does a transfer take`, `I tried to add money to my account but it did not work`).
- **Impact:** after any retraining, one off-topic sentence could slip over 0.6 with no other sign. The softmax confidence is not calibrated, so 0.6 is a rule of thumb, not a probability.
- **Why accuracy missed it:** accuracy only looks at sentences the model should know. It says nothing about inputs it should reject.
- **Next step (not done):** keep the off-topic list (now in `tests/helpers/behavioral_cases.py`) and re-run the behavioral tests after each retraining. A calibration step would be a better long-term fix.

**Take-away:** the test split is made of clean, single-request sentences, so a score on it measures that kind of input only. It cannot show what happens when a customer makes a typo, negates a sentence, asks two things or writes about something else. The behavioral tests keep those cases in the repository, so a future model can be compared on them and not only on accuracy.
