# QueueRoute: support inbox triage for an Indian digital bank

QueueRoute decides, for every incoming support message, one of seven queues or a handoff to a person (HUMAN), so the bank's operations team can stop paying Rs 12 a message for full manual triage. Against the client's own keyword router (Rs 62,705 per 1,000 messages on validation, mostly from fraud sent to the wrong queue), both of our systems are a large improvement and both pass every client term on the official frozen test: TF-IDF plus logistic regression at Rs 3,576 on validation and Rs 3,802 on the frozen test, and the PyTorch model (Word2Vec + BiLSTM), our pick, at Rs 2,211 on validation and Rs 4,485 on the frozen test. The client's keyword router fails the frozen test at Rs 59,593 (see the verdict table below).

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Verdict on the frozen test

Each system had one official frozen-test run with `client/accept.py test`, all three at commit `b05d78e` on a clean tree, logged in `results/test_runs.log`; the results are in `results/final/`, and the tag `v1-freeze` is on the commit that adds them (only `results/` and this README changed after the runs). **The freeze is late:** the gate closed Thu 10 Dec and these runs were made on Mon 14 Dec, because until #17 the keyword router and the baseline could only predict on validation. The log also keeps an earlier neural run from 11 Dec, made in a working copy without git history (commit `no-git`); it gave the same numbers as the official run.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | 84/240 FAIL | 9/300 | 547/2,418 = 22.6% FAIL | 2,418/3,380 = 71.5% | Rs 59,593 FAIL | **FAIL, 3 of 5 terms** (`results/final/keyword.json`) |
| TF-IDF plus logistic regression | 0/240 | 25/300 | 63/2,519 = 2.5% | 2,519/3,380 = 74.5% | Rs 3,802.37 | **PASS, all five terms** (`results/final/baseline.json`) |
| PyTorch model (Word2Vec + BiLSTM) | 3/240 | 25/300 | 46/2,770 = 1.7% | 2,770/3,380 = 82.0% | Rs 4,485.21 | **PASS, all five terms** (`results/final/neural.json`) |

**Recommendation: the PyTorch model**, chosen on validation (DEC-002) before the frozen test was run. On the frozen test it auto-routes 7.5 points more messages with fewer misroutes (1.7% against 2.5%), but it costs Rs 683 per 1,000 more than the baseline: its 3 missed fraud messages alone add Rs 1,775 per 1,000 (3 × Rs 2,000 over 3,380 messages), while the baseline missed none. We do not switch models on this result, because choosing by the frozen test would turn it into tuning data. It is the first thing to fix for `v2-improved`: a stricter fraud rule for the neural model, chosen on validation. Both systems fail field samples A and B (see Field samples).

## How to run it

```
bash setup.sh                     # CPU-only PyTorch and the libraries (not yet timed on a 2-core Codespace)
python client/build_data.py       # downloads and checks the data; builds the frozen test (network-bound; not yet timed)
python src/predict.py --text "My card has not arrived yet"   # route one message with the saved model, no training — ~1 s measured locally
python src/sweep.py --probs results/val/probs_baseline_val.npz --name baseline   # regenerate results/val/tradeoff_baseline.png
```

There is no single command yet that reproduces every result file from scratch. Doing that today means running, in order: `src/keyword_router.py`, `src/baseline.py`, `src/neural.py` (each writes its own validation predictions), then `src/sweep.py` to choose an operating point, then `client/accept.py score` and `client/accept.py test` per system. A wrapper script that chains these would close this gap; it does not exist yet.

## Architecture

```mermaid
flowchart LR
  subgraph Build once, from the client's unedited sources
    BD[client/build_data.py] --> FT[(data/frozen_test.csv, field_a.csv, oos_*.csv)]
    SP[src/data.py] --> SPL[(data/splits/train.csv, val.csv)]
  end
  subgraph Choose an operating point, on validation only
    SPL --> KR[src/keyword_router.py]
    SPL --> BL[src/baseline.py]
    SPL --> NN[src/neural.py]
    KR & BL --> SW[src/sweep.py: threshold sweep]
    NN --> NB[src/neural.ipynb: compare architectures, pick one]
    SW --> CFG[(config/baseline.json)]
    NB --> CFG2[(saved neural model and policy)]
  end
  subgraph Serve one message
    MSG[Incoming message] --> PR[src/predict.py prefers final_model_v2.pt, falls back to final_model.pt]
    CFG2 --> PR
    PR --> DC[src/decide.py: route to a queue or HUMAN]
    DC --> OUT[(queue, confidence)]
  end
  subgraph Score against the client's terms
    OUT --> AC[client/accept.py score / test]
    FT --> AC
    AC --> RES[(results/val, results/field, results/final)]
  end
```

`client/build_data.py` and `src/data.py` build the frozen test, the field samples and the train/validation split once, from the client's untouched Banking77 and CLINC150 sources. Each system turns a message into queue probabilities on validation; `src/sweep.py` searches those probabilities for an operating point that passes the five client terms, and the baseline's choice is written to `config/baseline.json`. At serving time, `src/predict.py` prefers the v2 bundle in `models/final_model_v2.pt` and falls back to `models/final_model.pt`; it applies the saved policy to return a queue or HUMAN with a confidence score, and `client/accept.py` — the client's own, unmodified scorer — turns any predictions file into the client's five terms.

**Two rounds of neural models.** The earlier round (`src/neural_notebook.ipynb`, `src/neural_new.ipynb`) is what `results/val/neural_policy.json` and `results/val/neural_a.json`–`neural_d.json` describe; those files are superseded. The round that shipped is `src/neural.ipynb`, which trained a Word2Vec-initialised BiLSTM against every alternative side by side (plain LSTM, FastText, BERT) and saved the winner to `models/final_model.pt` with its policy (`tau=0.97`, fraud fast lane `phi_route=0.8`). See DEC-002.

## The client's three claims

| Claim in the letter | Our answer | Evidence |
|---|---|---|
| 1. "About one message in five lands in the wrong queue." | **Roughly true on our data.** The client's keyword router misroutes 374 of 2,095 validation messages (17.9%), or 24.0% of the ones it auto-routes. The bank's own inbox rate is not verified | `results/val/keyword.json` |
| 2. "A vendor quoted 93% accuracy on the 77 intents. Can you beat that?" | **Not on this label set, and probably no one honestly can.** Our best model reaches 86.3% on 78 labels (validation). Two readers independently disputed 10% of a 50-label sample, which caps honest accuracy near 88–90%. Accuracy is also not what the bank pays for: cost per 1,000 messages is | `docs/DATA_AUDIT.md` section 6; DEC-002 |
| 3. "Our customers write the same way as the messages in your data." | **No.** The training data has no UPI, rupees, KYC or Hinglish. On other people's wording the shipped model's cost rises from Rs 2,211 (validation) to Rs 29,411 (field sample A), and it passes 1 of 5 terms on field sample B | `docs/DATA_AUDIT.md` section 7; `results/field/` |

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Baseline operating point: per-queue thresholds from `config/baseline.json` (FRAUD/CARDS/CHARGES/TOPUPS 0.36, TRANSFERS 0.34, CASH 0.30, ACCOUNT 0.21) | Shared threshold 0.30 (fails misroute and out-of-scope terms); shared 0.40 (fails the 70% coverage term); shared 0.36 (passes, but Rs 227.21/1,000 costlier) | `docs/DECISIONS.md` DEC-001 |
| Neural model: Word2Vec + BiLSTM, global cutoff `tau=0.97` with a fraud fast lane (`phi_route=0.8`: route straight to FRAUD above this, ahead of the cutoff) | Plain LSTM Rs 3,290 (misroutes 2.7%, close to the limit); FastText + BiLSTM Rs 3,034 (one fraud missed); BERT embeddings + BiLSTM Rs 4,384; earlier 77-class model A Rs 3,021 with out of scope at its limit (10/100). Chosen: Rs 2,211 on validation, Rs 4,485 and all terms passed on the frozen test | `docs/DECISIONS.md` DEC-002 |
| The one change from the error sheet: train out of scope as a 78th class | 30 baseline misroutes tagged (`docs/ERROR_SHEET.csv`): two_queues 8, map_disagreement 6, oos_as_banking 5, others 11; no fraud leaks. oos_as_banking is the costliest tag a model can fix. Before/after on validation: out of scope auto-routed 5 → 5 (prediction failed), cost Rs 3,763 → Rs 3,725. Word + character TF-IDF (Rs 2,891) is the strongest alternative, kept for v2 | `docs/DECISIONS.md` DEC-003 |
| Map change requests to the client | `country_support` → CARDS; merge the two currency-support intents; review top-up messages labelled CARDS. 16 of 30 errors trace to the map or labels | `docs/DECISIONS.md` DEC-005 |

**Stopping rule for the neural model:** Adam (lr 2e-3, batch size 64), gradient clipping at 5, early stopping on validation loss with patience 5 — the best epoch's weights are kept. The shipped run stopped at epoch 15 and kept epoch 10 (validation loss 0.517); every epoch's train and validation loss is in `results/neural_loss.csv`, curve `results/neural_loss.png`. Architecture: a 100-dim Word2Vec embedding table (trained on the training corpus, then fine-tuned) feeding a BiLSTM (hidden 128 per direction) with max- and mean-pooling over the real tokens, then two dense layers (512→256→128→78) with dropout 0.5 and Xavier initialisation. Documented in `src/neural.ipynb`, sections 6 and 8.

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset (CLINC150) — a genuine distribution-shift stress test, deliberately harder than the frozen test | 0 of 4 terms at the shipped model's threshold, with every misroute individually diagnosed (see below) | `results/field/field_a_neural.html`, `a_neural.json` |
| B | 30 messages written by people outside the team in an Indian context (the PRD's target is 40) | 1 of 5 terms; small n, so a couple of messages swing the percentages a lot | `results/field/b_w2v_lstm.json` |

**Field sample B agreement** (`python client/accept.py agree --file data/field_b.csv`): the two labellers agreed on **24 of 30 messages (80%)**, **Cohen's kappa 0.75**. The 6 disagreements were B003 (FRAUD vs ACCOUNT), B006 (CHARGES vs CARDS), B011 (CASH vs CARDS), B017 (FRAUD vs CHARGES), B020 (CARDS vs CHARGES) and B030 (OUT_OF_SCOPE vs CHARGES). The settled labels for the six disagreements match the first recorded label in each case, including FRAUD for the two suspected-fraud messages. The original adjudication procedure is pending confirmation. The settled label for each is in the `queue` column of `data/field_b.csv`, and the field sample was scored against that column.

Field sample A earns its place as the harder test the frozen test can't be: it is CLINC150 wording, not Banking77's, so it is the first real check of distribution shift. The shipped model holds its validation and frozen-test numbers on same-source text but drops sharply on A (53.1% auto-routed, cost Rs 29,411/1,000), and the detailed breakdown in `results/field/field_a_neural.html` traces every one of the 14 misroutes to a specific, fixable cause: two Banking77-taxonomy gaps ("freeze/block my account" has no training analogue), two card-brand associations ("visa", "american express" pull toward CARDS), a few unseen words, and some genuinely disputable gold labels. Three concrete v2 fixes follow directly: a fraud-keyword safety net ahead of the model, pretrained or FastText vectors so unseen words aren't blank, and lowercase/punctuation-normalised training copies to match field A's style. Field sample B (Indian-context, real people) is too small to read percentages from confidently, but points the same direction. This is useful evidence exactly because it's a harder test than the frozen one — it tells us precisely what to fix for v2, rather than just that something's wrong.

**Neural v2 (DEC-006):** five seeds of the same BiLSTM plus a word+character TF-IDF model cut validation cost to Rs 2,062 and field A cost from Rs 29,411 to Rs 6,589, with no fraud missed on either field sample; `python src/neural_v2.py` rebuilds it.

## Known limitations

- Field sample B contains 30 messages against the four-person target of 40. Six messages are labelled FRAUD, so report the error counts alongside any rates.
- The 50-message label-quality read (`docs/DATA_AUDIT.md` §6) found two independent readers jointly flagged 10% of training labels as wrong or genuinely ambiguous against the bank's own queue definitions — no model should be expected to exceed roughly 88–90% accuracy against this label set, which is useful context for judging any vendor's accuracy claim.
- On real-world-style phrasing (field sample A), the shipped model's accuracy drops well below its validation and frozen-test numbers; the cause is diagnosed and three fixes are already identified for v2 (see Field samples, above).
- On the frozen test the baseline is cheaper than the shipped neural model (Rs 3,802 against Rs 4,485), because the neural model missed 3 of 240 fraud messages and the baseline none. The ship choice was made on validation and is not changed by this result.
- The `v1-freeze` tag came four days after the freeze gate (Mon 14 Dec instead of Thu 10 Dec), and the top-up video was not recorded by Sun 13 Dec.
- The training data has no Indian usage at all: 0 occurrences of UPI, rupee, KYC, Aadhaar, NEFT, IMPS or Hinglish words, against 51 of GBP (`docs/DATA_AUDIT.md` section 7). Every such word is unknown to the models.
- 21 training texts also appear in the frozen test (0.6% of it). They were kept and are reported here rather than removed after seeing the test (DEC-004).
- The neural model learns out of scope from only 100 training messages (`data/oos_train.csv`), all from CLINC150. The frozen test reached 25 of its 30 allowed out-of-scope auto-routes.
- The before/after numbers of the one change (DEC-003) come from `src/ablation.py`'s own scoring, not yet from result files written by `client/accept.py`.
- `src/neural.ipynb` was re-run on 12 Dec and its outputs show that run, not the shipped one. With the same seed the results moved (Word2Vec: Rs 2,095 on validation but 10/100 out of scope and Rs 68,344 on field sample A). We kept the 11 Dec model in `models/final_model.pt`, which matches every number in this README (DEC-002).
- Every model was trained with one seed; earlier multi-seed runs moved cost by Rs 300–1,100, so close rankings (Word2Vec against FastText) are within noise.

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| Paddhati Singh Nirwan | Paddhati08 | Data and Evaluation Owner | Not recorded yet |
| Rakesh Kumar Reddy | RakeshIITGN | Baseline and Operating-Point Owner | Not recorded yet |
| Dhairya Joshi | dhairya244 | Neural Model Owner | Not recorded yet |
| Vidit Sharma | vidittsharmaa | Product and Field Owner | Not recorded yet |

Who did what, with pull request numbers: `docs/CONTRIBUTIONS.md`. Three of the four member blocks there are still blank.

## Videos

Main video, `video/main.mp4`: recording is next, now that every system has numbers to show. Planned chapters per `video/README.md`: 1 the client's problem in its money; 2 data, split and the leak check; 3 keyword router and baseline, and how the operating point was chosen; 4 the neural model, its loss curve and stopping rule; 5 field samples A and B; 6 standing against the terms and the planned Thursday change. One chapter per member, assigned by role.

Top-up video, `video/topup.mp4`: not recorded yet (due Sun 13 Dec, missed). It covers these changes:
- Freeze runs for all three systems, keyword Rs 59,593 FAIL, baseline Rs 3,802 PASS, neural Rs 4,485 PASS: commit b02a930 (code made runnable in 9cb7d0f).
- Neural v2 ensemble (DEC-006), validation Rs 2,211 → Rs 2,062, field A Rs 29,411 → Rs 6,589: commit 354467d.

## How we used AI

AI use is open for this build, and each significant chat is kept in `ai/`, one file per chat, per `ai/README.md`.

| Chat | Member | What it was used for | What was kept |
|---|---|---|---|


## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
