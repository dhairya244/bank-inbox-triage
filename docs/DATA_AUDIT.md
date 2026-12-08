TEMPLATE: delete this line when you fill this file.

# Data audit

Owner: <Data and Evaluation Owner>. Due at the Stage 1 gate, Mon 7 Dec, 23:59 IST.

Answer every question below with a number, a table or a short quote from the data, and name the script that produced it. A question you cannot answer yet stays visible with "open" and a date. Nothing here should be guessed.

## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---|---|---|
| Banking77 train | | | | | |
| Banking77 test | | | | | |
| CLINC150 | | | | | |

- Did `client/build_data.py` report that every file matches the client's copy?
- Copies of these datasets exist on other sites. Why does the source you use matter?

## 2. Counts and balance

- How many training messages does each intent have, and each queue once the official map is applied? Show the smallest and largest five intents.
- How does the queue mix of the training data compare with the frozen test? Why might the two differ?
- Which queue is smallest, and what does a small queue usually do to a model's errors on it?

## 3. Message length

- What are the shortest, median, 95th percentile and longest message lengths in words?
- Read the five longest and the five shortest messages. What will your system do with each kind, and with an empty message?

## 4. Repeats and conflicts

- How do you normalise text before comparing messages (case, punctuation, spaces)? Write the rule down.
- After normalising, how many training messages repeat? Does any text appear with two different intents?
- What do you do with repeats and conflicts (keep, drop, merge), and why? Record the decision in `docs/DECISIONS.md`.

## 5. Overlaps between sets

- Paste the output of `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`.
- How did you build the split: fraction, stratification, seed, and how repeats were kept on one side?
- Does any training text also appear in the frozen test? If so, what will you do about it, and how will you report it?

## 6. A 50-message read for label quality

Seed 42, drawn with `random.Random(42).sample()` over the Banking77 training rows (`data/audit_sample_50.csv`). Dhairya Joshi and Paddhati Nirwan each independently marked all 50 messages agree, disagree or unsure against `client/queues.md`, without seeing each other's answers first; combined in `data/audit_read_50.csv`.

- Dhairya: 44 agree, 4 unsure, 2 disagree (12% not fully agreed).
- Paddhati: 45 agree, 1 unsure, 4 disagree (10% not fully agreed).
- Agreement between the two readers directly: 47 of 50 (94%).
- Flagged by both readers independently (the strongest signal): 5 of 50 (10%) — S10, S15, S26, S43, S47.
- Flagged by only one reader: 1 of 50 (2%) — S42.

**Where it clusters:** three of the five both-flagged messages (S10, S26, S47) share the same pattern — a message about topping up a card is mapped to CARDS via the `apple_pay_or_google_pay` intent, when the actual request is about adding money, not the payment method. Both readers independently converged on this same cluster without seeing each other's notes first, which makes it a stronger finding than an isolated disagreement. A second, smaller pattern (S15, S43) is payment-dispute wording that is ambiguous between FRAUD/CHARGES or TRANSFERS/CARDS; on S43 the two readers did not even agree on which alternate queue was correct, underlining how genuinely ambiguous that wording is.

**What this means for any accuracy number:** with 10% of labels independently contested by two readers using the bank's own queue definitions, no model can honestly be expected to exceed roughly 88-90% accuracy against this label set. A model scoring higher is either matching the same label noise or being tested on an easier slice. This bears directly on the client's second claim: a vendor's 93% figure is not obviously impossible, but it should be treated with suspicion rather than taken as a ceiling to beat.

## 7. What the data lacks for an Indian bank

- List the words, payment systems, currency, languages and kinds of request an Indian customer would use that the training data does not contain. Count how often a few of them appear in training.
- How will field sample B test this gap, and what result would worry you?

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| | | |
