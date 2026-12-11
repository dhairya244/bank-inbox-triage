# Data audit

Owner: Paddhati Singh Nirwan (Data and Evaluation Owner). Section 6 by Dhairya Joshi and Paddhati Singh Nirwan (8 Dec). Sections 1–5, 7 and 8 completed 12 Dec 2026 from the committed data files.

Every number below comes from a script or a command named next to it. "Train" means `data/splits/train.csv` (8,002 rows) unless a row says otherwise.

## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---|---|---|
| Banking77 train | https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv | CC BY 4.0 | 10,003 | Use, share and adapt, including commercially, with attribution | Casanueva et al. (2020), Efficient Intent Detection with Dual Sentence Encoders, NLP4ConvAI, arXiv 2003.04807 |
| Banking77 test | https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv | CC BY 4.0 | 3,080 | Same as above | Same as above |
| CLINC150 | https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json | CC BY 3.0 | train 15,000 · val 3,000 · test 4,500 · oos_train 100 · oos_val 100 · oos_test 1,000 | Use, share and adapt with attribution | Larson et al. (2019), An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction, EMNLP |

- **Did `client/build_data.py` report that every file matches the client's copy?** Yes. Re-checked on 12 Dec: the SHA-256 of all three files in `data/raw/` equals the fingerprints in `build_data.SOURCES`, and `data/frozen_test.csv` and `data/field_a.csv` equal `build_data.EXPECTED_OUTPUT`.
- **Why the source matters.** Kaggle copies of both datasets carry "Unknown" licences and may be edited or re-split. The original repositories give a known licence, a citation, and the exact bytes the bank's frozen test was built from. A different copy would change the fingerprints, and `accept.py` would refuse the frozen test.

## 2. Counts and balance

**Per intent (train):** 77 intents, median 102 messages. The raw Banking77 file ranges from 35 to 187 per intent, median 127.

| Smallest five intents | n | Largest five intents | n |
|---|---|---|---|
| contactless_not_working | 28 | card_payment_fee_charged | 149 |
| virtual_card_not_working | 33 | balance_not_updated_after_cheque_or_cash_deposit | 145 |
| card_acceptance | 47 | direct_debit_payment_not_recognised | 145 |
| card_swallowed | 49 | wrong_amount_of_cash_received | 144 |
| lost_or_stolen_card | 66 | cash_withdrawal_charge | 141 |

**Per queue, train against the frozen test:**

| Queue | Intents | Train n | Train % | Frozen test n | Frozen test % |
|---|---|---|---|---|---|
| CHARGES | 17 | 2,048 | 25.6 | 680 | 20.1 |
| CARDS | 21 | 1,912 | 23.9 | 840 | 24.9 |
| TRANSFERS | 10 | 1,127 | 14.1 | 400 | 11.8 |
| TOPUPS | 9 | 951 | 11.9 | 360 | 10.7 |
| ACCOUNT | 9 | 810 | 10.1 | 360 | 10.7 |
| FRAUD | 6 | 639 | 8.0 | 240 | 7.1 |
| CASH | 5 | 515 | 6.4 | 200 | 5.9 |
| OUT_OF_SCOPE | – | 0 (100 more in `oos_train.csv`) | – | 300 | 8.9 |

- **Why the mixes differ.** The frozen test has exactly 40 messages per intent, so a queue's share follows its *number of intents*. Train follows how many messages Banking77 happened to collect per intent. CHARGES is over-represented in train (25.6% against 20.1%), and the frozen test adds 8.9% out of scope, which train does not have.
- **Smallest queue: CASH** (515 messages, 5 intents). A small queue usually gets lower recall: the model sees fewer ways of phrasing it and leans towards bigger neighbours (CARDS for "ATM card" wording). FRAUD (639) is also small, which is why the routing policy adds a fraud fast lane rather than relying on the top answer.

Computed with pandas `value_counts()` on `data/splits/train.csv`, `data/frozen_test.csv` and `client/intent_to_queue.csv`.

## 3. Message length

Words = whitespace-separated tokens, on train.

| Shortest | Median | 95th percentile | Longest |
|---|---|---|---|
| 2 | 10 | 30 | 79 |

- **Shortest five:** "Cancel Transaction", "Supported countries", "pending transaction?", "Transfer isn't working?", "Exchange fee help?". These are short but still name a topic. The models route them when confident, otherwise to HUMAN (the confidence cut-off does the work).
- **Longest five:** four are near-copies of a verification-results explanation ("You will hear back from us about your verification results in 10 minutes to a one hour timeframe…"), and one is a long merchant-refund story. These read like agent replies, not customer messages: probable label or source noise. The LSTM handles any length (packed sequences), and long messages are rare (95% are 30 words or fewer).
- **Empty message:** `src/predict.py` sends any input with no letters or digits to HUMAN with confidence 0.0, before the model runs.

## 4. Repeats and conflicts

- **Normalisation rule** (the same in `src/data.py` `normalize()` and `client/accept.py`): lower-case → replace every character that is not a-z, 0-9 or space with a space → collapse repeated spaces → strip.
- **Repeats in train after normalising:** 23 texts appear twice (46 rows, so 23 extra copies). Examples: "can i top up any amount", "why did you revert my top up", "why do i see an extra 1 charge on my statement". The raw Banking77 file has 31 extra copies.
- **Conflicts:** 1 text carries two intents: "has my top up gone through" is labelled both `pending_top_up` and `top_up_reverted`. Both map to TOPUPS, so the queue label does not conflict.
- **What we do:** keep repeats and the one conflict in train (23 rows of 8,002 = 0.3%; the conflict does not change the queue). Repeats are never split across train and validation: `src/data.py` step 8 drops any validation row whose normalised text appears in train. That removed 6 rows (validation has 1,995 banking rows, not 2,001). Recorded as DEC-004.

## 5. Overlaps between sets

Output of `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv` (12 Dec 2026):

```
Leak check: 8002 training rows, 2095 validation rows (text compared after lower-casing and removing punctuation)
Validation rows whose text also appears in training: 0   PASS
Rows of field_a.csv that appear in training: 0   PASS
Rows of field_b.csv that appear in training: 0   PASS
Repeated texts inside training: 23   (for your data audit)
Training texts that also appear in the frozen test: 21   (decide what to do, and record it)
Leak check passed
```

- **How the split was built** (`src/data.py`): Banking77 train (10,003) → 80/20 split with `train_test_split(test_size=0.2, stratify=intent, random_state=42)` → train 8,002, validation 2,001 → add the 100 messages of `data/oos_val.csv` to validation → drop validation rows that repeat a training text (6) → validation 2,095 (1,995 banking + 100 out of scope).
- **Training texts also in the frozen test: 21.** By queue: TOPUPS 9, CARDS 5, ACCOUNT 3, FRAUD 1, CASH 1, CHARGES 1, TRANSFERS 1. They are short, generic questions that both Banking77 files contain ("Is there an auto top up option?", "What is the top-up limit?"). **Decision:** keep them in train, because removing training rows after seeing the frozen test would itself be tuning on it. Report the overlap: 21 of 3,380 frozen messages (0.6%) could be easier than the rest. Recorded as DEC-004.
- **Timing note:** the split files were committed on 10 Dec (`ae9005b`), on the branch `dhairya/neural-tokeniser-sanity-check`, not on `main` by the Stage 2 gate. The validation set has not changed since it was first used: the 2,095 ids in `results/val/baseline.csv`, committed on 8 Dec (`4fd42f5`), are identical, in order, to the ids in today's `data/splits/val.csv`.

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

Word counts in train (whole-word, after normalising):

| Indian usage | Count in train | What train uses instead | Count |
|---|---|---|---|
| UPI, NEFT, IMPS, RTGS, IFSC | 0 each | GBP | 51 |
| rupee / rupees / Rs / INR / lakh | 0 each | pound / pounds | 36 / 28 |
| KYC, Aadhaar, PAN | 0 each | USD / dollar(s) | 20 / 10 |
| Paytm, GPay, PhonePe | 0 each | euro(s) | 5 |
| EMI | 0 | | |
| Hinglish (hai, nahi, kya, mera, paisa) | 0 each | | |

- **The gap:** Banking77 is written by UK-style customers of a multi-currency card. It has no Indian payment systems, no rupee amounts, no KYC or Aadhaar vocabulary and no Hinglish. Every one of those words reaches our models as an unknown word.
- **How field sample B tests it:** 30 messages written by people outside the team (`data/field_b.csv`). UPI appears in 2 and OTP in 2. Labelled twice: raw agreement 24/30 (80%), Cohen's kappa 0.75 (`python client/accept.py agree --file data/field_b.csv`).
- **The result that worries us:** on field sample B the shipped model missed 2 of 6 fraud messages and passed only 1 of 5 terms (`results/field/b_w2v_lstm.json`). With n = 30, a single message moves a rate by 3 points, so this is a warning, not a measurement. Any fraud message sent to a non-fraud queue on Indian wording is the outcome that would block go-live (PRD, Evidence item 2).

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| Keep the 23 repeats and 1 same-queue conflict in train; drop validation rows that repeat a training text | DEC-004 | Paddhati Singh Nirwan |
| Keep the 21 training texts that also appear in the frozen test, and report the overlap | DEC-004 | Paddhati Singh Nirwan |
| Add the 100 `oos_train.csv` messages as a 78th training class | DEC-003 | Dhairya Joshi |
| Raise change requests for the map rows our errors and the label read keep disputing | DEC-005 | Dhairya Joshi |
