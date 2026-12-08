# Decision log

Entries record the validation evidence, alternatives, and conditions that would change a decision. Metrics below come from the client scorer. Frozen-test results are not used to choose thresholds.

## Index

| ID | Date | Decision | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-001 | 2026-12-08 | Use queue-specific thresholds for the TF-IDF baseline | Rakesh | Pending teammate review |

## DEC-001 - Use queue-specific thresholds for the TF-IDF baseline

- **Date and owner:** 8 Dec 2026, Rakesh (Baseline and Operating-Point Owner). **Reviewed by:** Pending teammate review in the pull request.
- **P, Partition:** Validation split `data/splits/val.csv`, 2,095 messages. This decision was drafted before the Stage 2 pipeline was committed; the validation split remains untracked in this branch, so its commit history is not available. The initial `results/val/baseline.json` also has an empty `commit` field. Treat the decision as provisional until the split is committed and the baseline is rescored against that tracked split.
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
