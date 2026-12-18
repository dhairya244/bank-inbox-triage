# Decision log

Entries record the validation evidence, alternatives, and conditions that would change a decision. Metrics below come from the client scorer. Frozen-test results are not used to choose thresholds.

## Index

| ID | Date | Decision | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-001 | 2026-12-08 | Use queue-specific thresholds for the TF-IDF baseline | Rakesh | Pending teammate review |
| DEC-002 | 2026-12-11 | Ship Word2Vec + BiLSTM as the neural model; stopping rule; its operating point | Dhairya | Pending teammate review |
| DEC-003 | 2026-12-12 | The one change from the error sheet: out of scope as a 78th training class | Dhairya | Pending teammate review |
| DEC-004 | 2026-12-12 | Keep training repeats and the 21 frozen-test overlaps; report them | Paddhati (drafted by Dhairya) | Pending teammate review |
| DEC-005 | 2026-12-12 | Raise three change requests on the intent-to-queue map | Dhairya | Pending teammate review |
| DEC-006 | 2026-12-18 | Neural v2: 5-seed BiLSTM ensemble blended 80/20 with word+char TF-IDF | Dhairya | Pending teammate review |

## DEC-001 - Use queue-specific thresholds for the TF-IDF baseline

- **Date and owner:** 8 Dec 2026, Rakesh (Baseline and Operating-Point Owner). **Reviewed by:** Pending teammate review in the pull request.
- **P, Partition:** Validation split `data/splits/val.csv`, 2,095 messages. The baseline pipeline is committed at `4fd42f5`, and the scorer report records that commit. The validation split remains untracked in this branch, so its commit history is not available. Treat the decision as provisional until the split is committed and the baseline is rescored against that tracked split.
- **R, Reference first:** A shared threshold of 0.36 for every queue, with `phi_route=0.30` and `phi_human=0.10`, scored 1,561 messages auto-routed (74.5%), 39 misroutes (2.5%), 0/160 fraud messages sent to the wrong queue, 8/100 out-of-scope messages auto-routed, and Rs 3,803.34 per 1,000. All five client terms passed (`results/val/baseline_uniform_036.json`).
- **O, One change:** Keep the fraud and human thresholds at 0.30 and 0.10, and set separate queue thresholds from `config/baseline.json`: FRAUD 0.36, CARDS 0.36, CHARGES 0.36, TRANSFERS 0.34, TOPUPS 0.36, ACCOUNT 0.21, CASH 0.30. The scorer reports 1,604 messages auto-routed (76.6%), 40 misroutes (2.5%), 0/160 fraud messages sent to the wrong queue, 8/100 out-of-scope messages auto-routed, and Rs 3,576.13 per 1,000. All five terms pass (`results/val/baseline.json`). This lowers validation cost by Rs 227.21 per 1,000 versus the shared 0.36 threshold while auto-routing 43 more messages.
- **V, Verified outside the tuning split:** Not yet checked on field sample A or B. No out-of-sample claim is made here.
- **Alternatives considered, scored on the same validation split:**

  | Option | Validation result | Decision |
  |---|---|---|
  | Shared threshold 0.30 | 1,711 auto-routed (81.7%); 87/1,711 misroutes (5.1%); 0/160 fraud missed; 19/100 out-of-scope routed; Rs 3,860.62 per 1,000. Fails the out-of-scope and misroute terms. (`results/val/baseline_uniform_030.json`) | Eliminate |
  | Shared threshold 0.36 | 1,561 auto-routed (74.5%); 39/1,561 misroutes (2.5%); 0/160 fraud missed; 8/100 out-of-scope routed; Rs 3,803.34 per 1,000. Passes all terms. (`results/val/baseline_uniform_036.json`) | Keep as reference; choose queue-specific thresholds for lower cost |
  | Shared threshold 0.40 | 1,435 auto-routed (68.5%); 22/1,435 misroutes (1.5%); 0/160 fraud missed; 5/100 out-of-scope routed; Rs 4,200.48 per 1,000. Fails the 70% automation term. (`results/val/baseline_uniform_040.json`) | Eliminate |
- **E, Decision:** Use the queue-specific settings in `config/baseline.json` for the baseline. They pass every client term on validation and give a lower validation cost than the passing shared-threshold reference. The selected misroute rate is close to the 2.5% internal sweep target, so preserve that margin when making later changes.
- **What would change this decision:** Reconsider if scoring on the committed validation split or field samples fails any client term, or if a reproducible alternative passes all terms with lower validation cost. Do not use the frozen test to tune thresholds.

## DEC-002 - Ship Word2Vec + BiLSTM as the neural model

- **Date and owner:** 11 Dec 2026 (written up 12 Dec), Dhairya Joshi (Neural Model Owner). **Reviewed by:** pending teammate review in the pull request.
- **P, Partition:** Train = `data/splits/train.csv` (8,002) plus `data/oos_train.csv` (100) as a 78th class `out_of_scope`. Validation = `data/splits/val.csv` (2,095, of which 160 are fraud and 100 are out of scope). Seed 42. Everything below was chosen on validation; the frozen test was not used.
- **R, Reference first:** TF-IDF + logistic regression at its DEC-001 operating point: 0/160 fraud missed, 8/100 out of scope auto-routed, 2.5% misroutes, 76.6% auto-routed, Rs 3,576.13 per 1,000 (`results/val/baseline.json`).
- **O, One change:** a PyTorch BiLSTM classifier whose embedding starts from Word2Vec vectors trained on our training text. Architecture: embedding 2,371 × 100 → dropout 0.25 → BiLSTM 128 per direction (packed by true length) → max-pool and mean-pool over real words (512) → Dense 256 → Dense 128 (ReLU, dropout 0.5) → 78 outputs. Its own operating point, searched on validation over the cut-off `tau`, a fraud guard `phi_human` and a fraud fast lane `phi_route`: **`tau=0.97`, `phi_human=None`, `phi_route=0.8`**. Result: 0/160 fraud missed, 4/100 out of scope, 21/1,779 misroutes (1.2%), 84.9% auto-routed, **Rs 2,210.98 per 1,000**. All five terms pass (11 Dec run of `src/neural.ipynb`; predictions `results/compare/w2v_lstm_val.csv`, regenerated from `models/final_model.pt` and re-scored with `accept.py` on 12 Dec: same numbers).
- **Stopping rule (fixed before training):** Adam, learning rate 2e-3, batch 64, gradient clipping at 5. After every epoch, measure train and validation cross-entropy with dropout off. Keep the weights of the epoch with the lowest validation loss. Stop after 5 epochs without improvement, max 40. Word2Vec + BiLSTM: best epoch 10 (train loss 0.152, validation loss 0.517), stopped at epoch 15. Loss log of the shipped run, every epoch: `results/neural_loss.csv` (copied from the 11 Dec notebook output), with its curve `results/neural_loss.png`. The older image `results/compare/figures/w2v_lstm_loss.png` and the other models' files in `results/compare/` come from the 12 Dec re-run (below); only `w2v_lstm_val.csv`, `bert_lstm_val.csv` and `final_policy.json` there belong to the shipped 11 Dec model.
- **V, Verified outside the tuning split:**
  - Frozen test, one official run on 11 Dec: 3/240 fraud missed, 25/300 out of scope, 46/2,770 misroutes (1.66%), 81.9% auto-routed, Rs 4,485.21. **PASS on all five terms** (`results/final/neural.json`, `results/test_runs.log`).
  - Field sample A (360 CLINC150 messages): fails 4 of 4 applicable terms, Rs 29,411 (`results/field/a_neural.json`).
  - Field sample B (30): fails 4 of 5 terms; 2/6 fraud missed (`results/field/b_w2v_lstm.json`).
- **Alternatives considered, same data, same scoring, each at its own operating point chosen on validation:**

  | Option | Validation result | Decision |
  |---|---|---|
  | Embedding (random start) + LSTM, last state → Linear, no dropout | 0/160 fraud, 5/100 OOS, 2.7% misroutes, 79.9% auto, Rs 3,289.74. Best epoch 13: train loss 0.073 against validation 0.810, the largest overfitting gap | Eliminate: misroutes close to the 3% limit, and more expensive |
  | FastText + same BiLSTM | 1/160 fraud, 4/100 OOS, 1.0% misroutes, 85.5% auto, Rs 3,033.89 | Eliminate: one missed fraud message adds about Rs 955 per 1,000 on its own. Runner-up; better on field sample A (Rs 23,611) |
  | BERT input embeddings + same BiLSTM (`src/bert_modal.ipynb`) | 1/160 fraud, 7/100 OOS, 1.3% misroutes, 74.6% auto, Rs 4,383.77 | Eliminate: costlier, more out of scope let through, needs a download and a GPU |
  | Earlier round, models A–D, 77 classes, no out-of-scope class (`results/val/neural_a.json`) | Model A: 0/160 fraud, 10/100 OOS, Rs 3,020.53 | Superseded: out of scope at its limit |

- **E, Decision:** ship Word2Vec + BiLSTM. It passes every term on validation with the lowest cost (Rs 1,365 per 1,000 below the baseline) and passed every term on the frozen test. It is saved with its vocabulary, queue map and policy as one bundle, `models/final_model.pt`, which `src/predict.py` loads without retraining.
- **Re-run on 12 Dec:** the notebook was run again and its outputs now show that run. Same code and seed, but the numbers moved (training is not bit-for-bit repeatable across machines). The re-run's Word2Vec model cost Rs 2,095 on validation, but let 10/100 out-of-scope messages through (right at the limit), had 2.2% misroutes and cost Rs 68,344 on field sample A with 11/90 fraud missed. We kept the 11 Dec model, which is better on every term except a Rs 116 validation cost gap and is the one the frozen test was run on. The re-run's other models: plain LSTM Rs 4,178, FastText Rs 3,097, BERT Rs 5,363 on validation; Word2Vec still ranked first.
- **What would change this decision:** one seed per model; earlier five-seed runs moved cost by Rs 300–1,100, so the gap to FastText is within noise. Reconsider if a multi-seed comparison reverses the ranking, or if adjudicated field sample B shows a fraud message routed to a non-fraud queue at a size large enough to measure.

## DEC-003 - The one change from the error sheet: out of scope as a 78th training class

- **Date and owner:** 12 Dec 2026, Dhairya Joshi. **Reviewed by:** pending.
- **P, Partition:** validation only (`data/splits/val.csv`).
- **The reading:** `docs/ERROR_SHEET.csv` holds 30 misroutes of the baseline on validation, selected by `src/errors.py --probs results/val/probs_baseline_val.npz --config config/baseline.json` (fraud leaks first, then highest confidence). Tag counts: two_queues 8, map_disagreement 6, oos_as_banking 5, other 3, negation 2, too_short 2, label_noise 2, unseen_word 1, two_requests 1. None of the 30 is a fraud leak; 3 are false fraud alarms.
- **Pricing the tags:** two_queues, map_disagreement and label_noise (16 of 30) come from the queue map and the labels. A model change cannot fix them, so they go to the client as change requests (DEC-005). Of the tags a model change can act on, **oos_as_banking** is the costliest: each one is a Rs 40 misroute, and the out-of-scope term is the baseline's tightest (8/100 against a limit of 10). The cause is visible in `src/baseline.py`: it trains on 77 intents only, so the model has no way to say "none of these".
- **O, One change:** add the 100 messages of `data/oos_train.csv` as a 78th class; out-of-scope probability belongs to no queue. Everything else unchanged. Experiment T14 in `src/ablation.py`.
- **Expected:** out-of-scope auto-routes fall below 5 at a similar cost. (This expectation is recorded after the run; the ablation already existed when this entry was written.)
- **Before and after**, both with the same threshold search in `src/ablation.py` (uniform threshold, fraud rules, all five terms must pass). `ablation.py` saves each run's predictions at its best setting, and `client/accept.py score` scored them (14 Dec):

  | Run | Setting | Auto-routed | Misroutes | Fraud missed | OOS auto-routed | Cost per 1,000 | File |
  |---|---|---|---|---|---|---|---|
  | Before: 77 classes | tau 0.37, phi_route 0.3, phi_human 0.1 | 1,558/2,095 (74.4%) | 36 (2.3%) | 0 | 5 | Rs 3,763.25 | `results/val/dec003_before.json` |
  | After: + out of scope as 78th class | tau 0.36, phi_route 0.3, phi_human 0.1 | 1,568/2,095 (74.8%) | 37 (2.4%) | 0 | 5 | Rs 3,725.06 | `results/val/dec003_after.json` |

- **Result:** the out-of-scope count did **not** move (5 → 5); cost fell by Rs 38 per 1,000 and automation rose 0.4 points. The prediction failed. The likely reason: at its best threshold the reference already hands most out-of-scope messages to HUMAN, because their probability spreads over many intents. A 78th class mainly lowers confidence on messages that were already below the cut-off.
- **Where it still paid off:** the same change is part of every neural model (DEC-002), where out of scope dropped from 10/100 (earlier 77-class model A) to 4/100. That comparison also changes the architecture, so it is supporting evidence, not a clean one-change test.
- **Alternatives run in the same script:** T11 stopword removal + stemming: Rs 5,159, and it deletes the negations FRAUD depends on (fixed-rule fraud misses 9 → 11). T12 predicting the 7 queues directly: Rs 3,393. T13 word + character TF-IDF: **Rs 2,891, OOS auto 3**, the largest gain. T13 targets unseen words and spellings (1 row in the sheet), so it was not the change the tags pointed to, but it is the first candidate for `v2-improved`.
- **Scored by the client's scorer:** the numbers above come from `accept.py score` on the saved prediction files, and they match `ablation.py`'s own printout to the rupee. `src/ablation.py`, with the step that saves these files, comes in with Rakesh's baseline PR; after that, `python src/ablation.py` regenerates `results/val/dec003_before.csv` and `dec003_after.csv`.

## DEC-004 - Keep training repeats and the frozen-test overlaps, and report them

- **Date and owner:** 12 Dec 2026, Paddhati Singh Nirwan (Data and Evaluation Owner); drafted by Dhairya Joshi from `docs/DATA_AUDIT.md` sections 4–5. **Reviewed by:** pending.
- **Evidence:** `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv` passes: 0 validation, field A or field B texts in train. It reports 23 repeated texts inside train and 21 training texts that also appear in the frozen test. One normalised text carries two intents, both TOPUPS.
- **Alternatives:**

  | Option | Effect | Decision |
  |---|---|---|
  | Drop the 23 repeats from train | Removes 0.3% of rows; no queue conflict to fix | Rejected: no measurable gain, and it changes a committed split |
  | Drop the 21 frozen-test overlaps from train | Choosing training rows by looking at the frozen test is itself a use of the test | Rejected |
  | Keep both, report both | Frozen-test results may be slightly easier on 21 of 3,380 messages (0.6%) | **Chosen** |

- **Split rule that stays:** validation rows that repeat a training text are dropped (`src/data.py` step 8: 6 rows), so no text sits on both sides.
- **What would change this decision:** a frozen-test error analysis showing the overlapping 21 messages behave differently from the rest.

## DEC-005 - Raise three change requests on the intent-to-queue map

- **Date and owner:** 12 Dec 2026, Dhairya Joshi. **Reviewed by:** pending. We keep scoring on the official map until the client agrees a change.

  | Request | Evidence | Expected effect |
  |---|---|---|
  | Move `country_support` from ACCOUNT to CARDS | Error sheet V01976, V01996, V01981: "Can I use my card in Austria?", "can usa residents get a card?" are card-eligibility questions | Fewer ACCOUNT ↔ CARDS misroutes |
  | Put `fiat_currency_support` (CHARGES) and `supported_cards_and_currencies` (CARDS) in one queue | Error sheet V00184, V00179, V00592: the two intents describe the same question and the model swaps them in both directions | Removes a misroute pattern a model cannot learn |
  | Review top-up messages labelled `supported_cards_and_currencies` or `apple_pay_or_google_pay` (CARDS) | Error sheet V00591, V00595; data audit section 6: both readers independently flagged S10, S26, S47 | Fewer label-noise errors between TOPUPS and CARDS |

## DEC-006 - Neural v2: 5-seed ensemble blended with word + character TF-IDF

Five seeds of the v1 model averaged, mixed 80/20 with word+char TF-IDF, picked on validation out of 7 options (`results/val/neural_v2_candidates.csv`, `src/neural_v2.py`). Validation Rs 2,211 → Rs 2,062, misroutes 21 → 9; field A Rs 29,411 → Rs 6,589 and field B Rs 143,200 → Rs 6,800, with 0 fraud missed on both (`results/*/neural_v2.json`, `a_neural_v2.json`, `b_neural_v2.json`).
