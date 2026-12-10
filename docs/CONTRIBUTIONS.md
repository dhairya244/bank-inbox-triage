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
| Files I own | `src/neural.py`, the loss log and training/validation curve |
| Pull requests I authored | TBD, update once this PR is merged |
| Pull requests I reviewed | None yet |
| Decisions I own | None yet, will log the stopping-rule and model-choice decision in `docs/DECISIONS.md` once the neural model is trained (Stage 3) |
| The one number I will defend, and its file | TBD, expected to be the neural model's validation result at its chosen threshold, `results/val/neural.json` (not yet run) |
| My chapter in the main video (start time) | TBD, video not yet recorded |

### Vidit Sharma (vidittsharmaa)

| Field | Entry |
|---|---|
| Role | Product and Field Owner |
| Files I own | [Product requirements](PRD.md), `src/predict.py`, field sample B scoring, and the cost chart |
| Pull requests I authored | PRD and contribution entry on `vidit/prd`; PR number pending |
| Pull requests I reviewed | Pending confirmation |
| Decisions I own | Define the acceptance targets and human handoff guardrails, and recommend whether to ship based on routing safety and cost. Final recommendation depends on field and frozen-test evidence. |
| The one number I will defend, and its file | Rs 3,576.13 per 1,000 messages for the TF-IDF baseline on validation, from [the client scorer report](../results/val/baseline.json) |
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
