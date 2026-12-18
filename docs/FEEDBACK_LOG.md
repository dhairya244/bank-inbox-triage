# Feedback log

Write down every piece of feedback within an hour of your presentation, word for word, before memory softens it. Number each entry by project and kind: `B3-F1`, `B3-F2` for Build 3 feedback, `B2-G1` for a Build 2 growth move, `B1-G1` for a Build 1 growth move. Then address it in commits whose messages start with that number, for example `B3-F2: re-choose the neural threshold on validation`. The improved submission is read from your git history after the feedback date, so an item counts only when a commit shows it.

Improved submission: tag `v2-improved` by Sun 20 Dec 2026, 23:59 IST (proposed).

## Items

| # | Feedback or growth move, word for word | Source and date | Project (Build 3, 2 or 1) | What we changed, and why | Commit hashes | Number before and after, with file | Owner |
|---|---|---|---|---|---|---|---|
| B3-F1 | "Where is scorer evidence in results/final/keyword.json and results/final/baseline.json to support the README verdict table, and which commit does results/final/neural.json correspond to without v1-freeze?" | PM review, issue #2, 14 Dec | Build 3 | Ran the frozen test once per system on a clean commit and tagged v1-freeze | b02a930, 9cb7d0f | Keyword and baseline: no run → Rs 59,593 FAIL and Rs 3,802 PASS (`results/final/`) | Dhairya |
| B3-F2 | "Where is the top-up video (R10) due 13 Dec? The client expects a 3-minute video on improvements since the main video with before/after numbers and commits." | PM review, issue #2, 17 Dec | Build 3 | Listed each improvement with its commit in the README Videos section; video still to record | 354467d | Field A cost Rs 29,411 → Rs 6,589 (`results/field/a_neural_v2.json`) | Team |
| B3-F3 | Presentation feedback from 11–12 Dec, to be added word for word by the team | Presentation | Build 3 | | | | Team |

Before you tag `v2-improved`, the owner of each entry should be able to explain it without notes: what changed, why, and which number moved.

## How Build 1 and Build 2 improvements count (proposed)

This rule is proposed and may change before it is confirmed.

- Each completed growth move on your Build 1 or Build 2 project, logged here with its commit hashes, counts as one addressed item.
- At most two such items count per learner.
- At least one of your counted items must be Build 3 feedback.
- A commit is credited once, in one place only.

The growth guide (`C2_W10_Build3_Growth_Guide.pdf`, shared separately on the LMS) describes the growth moves and what each must show.
