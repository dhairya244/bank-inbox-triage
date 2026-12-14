# Who did what

Marks are individual. Each member's marks rest on that member's own commits, reviews, answers and chapter in the main video. A member whose contribution is thin can score lower than the team. This file is the map that points to that evidence; the evidence itself is the git history.

## Rules every member follows

1. Commit under your own GitHub account, with the name and email of that account.
2. Every change lands through a pull request reviewed by a named teammate. Nobody merges their own pull request.
3. Work done in a pair carries a `Co-authored-by:` line in the commit message for the second person.
4. Every member has a chapter in the main video and explains their own part in it.
5. Any member may be asked about any part of the project, so read every pull request your team merges.

## Roles

| Role | Owns in code | Owns as a decision |
|---|---|---|
| Data and Evaluation Owner | `src/data.py`, the split, the leak check, the final frozen-test runs | What counts as a fair test |
| Baseline and Operating-Point Owner | `src/baseline.py`, the trade-off chart | The threshold and any fraud rule |
| Neural Model Owner | `src/neural.py`, the loss log and curve | The stopping rule and the model choice |
| Product and Field Owner | `src/predict.py`, field sample B scoring, the cost chart, `docs/PRD.md` | Whether to ship, in the client's money |

Team of three: there is no Product and Field Owner. The PRD goes to the Data Owner, `src/predict.py` to the Baseline Owner and the cost chart to the Neural Owner, and all three gather field sample B, which has 30 messages.

## Members

Copy one block per member. Each member fills and commits their own block.

### Dhairya Joshi (dhairya244)

| Field | Entry |
|---|---|
| Role | Neural Model Owner |
| Files I own | `src/neural.py` (tokeniser, vocabulary, 100-message overfit check), `src/neural.ipynb` (every neural model, loss curves, stopping rule, final model), `models/final_model.pt`, `models/word2vec.joblib`, `results/neural_loss.csv` and `results/neural_loss.png` (loss log and curve of the shipped model), `results/compare/`, `results/val/neural.json`, `results/val/dec003_before.*` and `dec003_after.*`; the cause tags in `docs/ERROR_SHEET.csv`; `docs/DATA_AUDIT.md` sections 1 to 8 (section 6 with Paddhati) |
| Pull requests I authored | #1 (my contributions block), #3 (remove the template line), #5 (remove the misplaced Paddhati/ folder), #10 (data audit section 6 and `audit_read_50.csv`), #11 (tokeniser, overfit check and first neural models), #13 (shipped neural model, decisions DEC-002 to DEC-005, error sheet tags, data audit), #16 (loss log, DEC-003 before and after scorer files, 11 Dec frozen-test log), the v1-freeze PR (one official frozen-test run each for the keyword router, the baseline and the neural model, the README verdict table and the cost chart) |
| Pull requests I reviewed | #8 (keyword router), #9 (TF-IDF baseline and threshold sweep) and #14 (predict.py, field sample B and cost chart), all merged by me |
| Decisions I own | DEC-002 (neural model choice, stopping rule and operating point), DEC-003 (the one change from the error sheet), DEC-005 (change requests on the queue map) |
| The one number I will defend, and its file | Rs 2,210.98 per 1,000 on validation for Word2Vec + BiLSTM at `tau=0.97`, `phi_route=0.8`, all five terms passed (`results/val/neural.json`); frozen test Rs 4,485.21, all five terms passed (`results/final/neural.json`) |
| My chapter in the main video (start time) | Chapter 4, the neural model, its loss curve and stopping rule (start time) |

### Vidit Sharma (vidittsharmaa)

| Field | Entry |
|---|---|
| Role | Product and Field Owner |
| Files I own | [Product requirements](PRD.md), `src/predict.py`, `src/check_field_b.ipynb`, `src/cost_chart.py`, `results/cost_chart.png`, `data/field_b.csv` and `results/field/b_*.json` |
| Pull requests I authored | #12 (PRD and contribution entry), #14 (prediction command, field sample B evidence and cost chart) |
| Pull requests I reviewed | #7 (audit read data), #15 (built data files) and #17 (keyword router and baseline predict on any file), all merged by me |
| Decisions I own | Define the acceptance targets and human handoff guardrails, and recommend whether to ship based on routing safety and cost. Final recommendation depends on field and frozen-test evidence. |
| The one number I will defend, and its file | Word2Vec + BiLSTM sent 2 of 6 fraud messages to a non-fraud queue on [Field B](../results/field/b_w2v_lstm.json), triggering the PRD's release hold. |
| My chapter in the main video (start time) | Product framing, field evidence, and the ship decision (start time) |

### Rakesh Kumar Reddy (RakeshIITGN)

| Field | Entry |
|---|---|
| Role | Baseline and Operating-Point Owner |
| Files I own | `src/keyword_router.py`, `src/baseline.py`, `src/sweep.py`, `src/route.py`, `src/decide.py`, `src/errors.py`, `src/ablation.py`, `config/baseline.json`, `models/tfidf.joblib`, `models/logreg.joblib`, `models/queue_matrix.joblib`, `results/val/keyword.*`, `results/val/baseline*`, `results/val/tradeoff_baseline.png`, `results/field/a_keyword.*`, `a_baseline.*`, `b_keyword.csv`, `b_baseline.csv` |
| Pull requests I authored | #8 (keyword router), #9 (TF-IDF baseline and threshold sweep), #17 (keyword router and baseline predict on any file, field predictions, `ablation.py`), #18 (`ablation.py` saves the DEC-003 before and after predictions) |
| Pull requests I reviewed | #10 (data audit section 6), #11 (first neural models), #12 (PRD), #13 (shipped neural model and decisions) and #16 (loss log and DEC-003 files), all merged by me; #__ (second review of the 30 error sheet tags) |
| Decisions I own | DEC-001 (queue-specific thresholds for the TF-IDF baseline, and its fraud rule) |
| The one number I will defend, and its file | Rs 3,576.13 per 1,000 for the TF-IDF baseline on validation, all five terms passed (`results/val/baseline.json`) |
| My chapter in the main video (start time) | Chapter 3, keyword router and baseline, and how the operating point was chosen (start time) |

### Paddhati Singh Nirwan (Paddhati08)

| Field | Entry |
|---|---|
| Role | Data and Evaluation Owner |
| Files I own | `src/data.py` (the train/validation split and the leak check), `data/splits/train.csv` and `data/splits/val.csv`, `data/audit_sample_50.csv` and `data/audit_read_50.csv`, the built data files (`data/frozen_test.csv`, `data/field_a.csv`, `data/oos_train.csv`, `data/oos_val.csv`) |
| Pull requests I authored | #7 (audit read data for the data audit), #15 (built frozen test, field sample A and out-of-scope files) |
| Pull requests I reviewed | #1 (Dhairya's contributions block), #3 (template line removed) and #5 (misplaced `Paddhati/` folder removed), all merged by me |
| Decisions I own | DEC-004: keep the 23 repeated texts in train and the 21 training texts that also appear in the frozen test, and report them instead of quietly dropping them. That is what counts as a fair test |
| The one number I will defend, and its file | 0 leaks: no validation, field A or field B text appears in train; train 8,002 rows, validation 2,095 rows including 100 out-of-scope (`python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`) |
| My chapter in the main video (start time) | Chapter 2, data, the split and the leak check (start time) |
