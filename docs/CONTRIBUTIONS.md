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
| Files I own | `src/neural.py` (tokeniser, vocabulary, 100-message overfit check), `src/neural.ipynb` (every neural model, loss curves, stopping rule, final model), `models/final_model.pt`, `models/word2vec.joblib`, `results/compare/` loss curves; co-author of `docs/DATA_AUDIT.md` section 6 |
| Pull requests I authored | #1 (my contributions block), #3 (remove the template line), #5 (remove the misplaced Paddhati/ folder), #10 (data audit section 6 and `audit_read_50.csv`), #11 (tokeniser, overfit check and first neural models) |
| Pull requests I reviewed | #8 (keyword router) and #9 (TF-IDF baseline and threshold sweep), both merged by me |
| Decisions I own | DEC-002 (neural model choice, stopping rule and operating point), DEC-003 (the one change from the error sheet), DEC-005 (change requests on the queue map) |
| The one number I will defend, and its file | Rs 4,485.21 per 1,000 on the frozen test, all five terms passed (`results/final/neural.json`); Rs 2,210.98 on validation at `tau=0.97`, `phi_route=0.8` |
| My chapter in the main video (start time) | Chapter 4, the neural model (start time to be added once `video/main.mp4` is joined) |

### Vidit Sharma (vidittsharmaa)

| Field | Entry |
|---|---|
| Role | Product and Field Owner |
| Files I own | [Product requirements](PRD.md), `src/predict.py`, `src/check_field_b.ipynb`, `src/cost_chart.py`, `data/field_b.csv` and `results/field/b_*.json` |
| Pull requests I authored | #12 (PRD and contribution entry) |
| Pull requests I reviewed | #7 (merged) |
| Decisions I own | Define the acceptance targets and human handoff guardrails, and recommend whether to ship based on routing safety and cost. Final recommendation depends on field and frozen-test evidence. |
| The one number I will defend, and its file | Word2Vec + BiLSTM sent 2 of 6 fraud messages to a non-fraud queue on [Field B](../results/field/b_w2v_lstm.json), triggering the PRD's release hold. |
| My chapter in the main video (start time) | Product framing, field evidence, and the ship decision; start time pending |

### <Name> (<GitHub handle>)

| Field | Entry |
|---|---|
| Role | |
| Files I own | |
| Pull requests I authored | |
| Pull requests I reviewed | |
| Decisions I own | |
| The one number I will defend, and its file | |
| My chapter in the main video (start time) | |

### <Name> (<GitHub handle>)

| Field | Entry |
|---|---|
| Role | |
| Files I own | |
| Pull requests I authored | |
| Pull requests I reviewed | |
| Decisions I own | |
| The one number I will defend, and its file | |
| My chapter in the main video (start time) | |
