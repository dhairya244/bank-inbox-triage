# Product requirements: support inbox triage for the bank

| Owner | Reviewed by | Version and date | Pull request |
|---|---|---|---|
| Vidit Sharma (Product and Field Owner) | Rakesh Kumar Reddy (review pending) | v1.1, 12 Dec 2026 (alternatives and field sample B updated with results) | Pending |

## T: Task. The problem in the client's money

The Indian digital bank receives about 40,000 support messages a week. Its keyword router leaves agents to correct misroutes, and manual triage costs Rs 12 per message (Rs 12,000 per 1,000 at full manual coverage). Return one of seven queues or HUMAN, with a confidence score, so operations can lower costs while keeping suspected fraud out of ordinary queues. The bank, volume and costs are invented for teaching.

```mermaid
flowchart LR
  A[Customer submits message] --> B{Routing policy}
  B -- Clear fraud --> C[Fraud desk acts]
  B -- Confident banking request --> D[Queue agent handles it]
  B -- Needs review --> E[Triage agent reads and routes]
  E --> C
  E --> D
  E --> F[Handle out-of-scope request]
  C --> G[Operations lead reviews safety and cost]
  D --> G
  F --> G
```

**First client claim to check:** About one in five messages goes to the wrong queue. On validation, the keyword router misrouted 374 of 2,095 incoming messages (17.9%), or 374 of 1,561 auto-routes (24.0%). This measures the supplied router on the supplied data. The bank's own inbox rate remains unverified. [Scorer report](../results/val/keyword.json)

## R: Risk. What each wrong call costs

| Wrong call | Who is hurt, and how | Scorer cost | Cost left out |
|---|---|---|---|
| Fraud sent to an ordinary queue | Customer waits while the card stays live | Rs 2,040 (Rs 40 plus Rs 2,000) | Further losses and loss of trust |
| Ordinary queue misroute | Customer waits while an agent moves the ticket | Rs 40 | Repeat contacts and longer queues |
| Out-of-scope message auto-routed | Queue agent handles an unrelated ticket | Rs 40 | Distraction from banking requests |
| Clear banking request sent to HUMAN | Triage agent reads and routes it | Rs 12 | Peak-hour backlog |

## I: Inputs. What we have and what we lack

- Banking77 supplies 10,003 training-source messages across 77 intents, mapped to seven queues. CLINC150 supplies the out-of-scope examples and field sample A (360 banking and card messages).
- The [data audit](DATA_AUDIT.md) found that both readers flagged 5 of 50 labels, including top-ups mapped to CARDS. Coverage of Indian usage such as UPI, rupee amounts, KYC and Hinglish remains an open question.
- Field sample B has 30 de-identified messages from people outside the team (target was 40). Two teammates labelled each independently: raw agreement 24/30 (80%), Cohen's kappa 0.75 (`accept.py agree`). The adjudicated labels are scored separately from the frozen test. Tune on validation only.

## Scope and non-goals

- **In scope** — Text routing through a single-message command using a saved model, a queue or HUMAN with confidence, and a proof table on the frozen test.
- **Out of scope** — Live Freshdesk integration, customer auto-replies, automatic card freezes, and changing the official queue map.

## Success measures linked to the client terms

Use [the unchanged scorer](../client/accept.py). On the current validation split (2,095 messages, 160 fraud and 100 out of scope), use the proposed targets below to leave room for performance to drop on unseen messages.

| Measure | Frozen acceptance limit | Proposed validation target | JSON evidence key |
|---|---|---|---|
| Fraud sent to a non-fraud queue | At most 4/240 | At most 1/160 | `fraud_missed / fraud` |
| Out-of-scope auto-routes | At most 30/300 | At most 8/100 | `oos_auto / oos` |
| Misroutes among auto-routes | At most 3% | At most 2.5% | `mis / auto` |
| Auto-routing coverage | At least 70% | At least 73% | `auto / n` |
| Cost per 1,000 messages | Below Rs 12,000 | Below Rs 10,000 | `cost` |

Cost is 1,000 × (Rs 40 × misroutes + Rs 12 × handoffs + Rs 2,000 × fraud misses) divided by all messages. Evidence goes in [validation](../results/val/) and, at the freeze, in `results/final/`.

## A: Alternatives. Compared on validation, updated 12 Dec 2026

| Option | Evidence for | Deciding drawback | Cost per 1,000 and decision |
|---|---|---|---|
| [Keyword router](../results/val/keyword.json) | 2/100 out-of-scope auto-routes | 55/160 fraud sent to the wrong queue | Rs 62,705.49. Keep as the reference only. |
| [TF-IDF + logistic regression](../results/val/baseline.json) | 0/160 fraud misses and 8/100 out-of-scope auto-routes | 40/1,604 misroutes (2.49%) | Rs 3,576.13. Passes every term; kept as the fallback. |
| [PyTorch model A](../results/val/neural_a.json), 77 classes | 0/160 fraud misses and 34/1,681 misroutes (2.02%) | 10/100 out-of-scope auto-routes, above the proposed margin | Rs 3,020.53. Superseded. |
| PyTorch Word2Vec + BiLSTM, 78 classes ([DEC-002](DECISIONS.md)) | 0/160 fraud misses, 4/100 out-of-scope auto-routes, 1.2% misroutes, 84.9% auto-routed | Fails field sample A (Rs 29,411) on unfamiliar wording | Rs 2,210.98. **Chosen.** Frozen test: all five terms pass, Rs 4,485.21 ([final](../results/final/neural.json)). |

## G: Guardrails. When the system hands over

| Condition | Required check before release |
|---|---|
| Empty, whitespace-only or nonsense input | Run the saved-model command with an empty string, spaces and punctuation-only text. Each returns HUMAN. |
| Out of scope, unclear or below the selected queue threshold | Try a nonbanking query and an ambiguous request, and check the confidence boundary. Each case below the threshold returns HUMAN. Score out-of-scope errors separately. |
| Suspected fraud without enough confidence for direct fraud routing | Check lost-card and unrecognised-payment cases, including mixed requests. Expected outcome is FRAUD or HUMAN. |

## E: Evidence that would change the decision

1. Hold release if the official `v1-freeze` run fails any frozen acceptance term, including cost or coverage.
2. Hold release if adjudicated field sample B shows any fraud sent to a non-fraud queue. Report the fraud denominator and the A/B field scores separately. Missing field evidence or too few relevant examples leaves the client’s wording claim unresolved.

## Risks to the project this week

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Local wording or disputed labels hide fraud errors | High | High | Gather varied field messages, label independently and inspect every fraud miss | Product and Field Owner |
| Threshold tuning contaminates the frozen test | Medium | High | Lock settings on validation and record one official run per system at the freeze | Data and Evaluation Owner |

Source: Build 3 Project Brief, pp. 3–8 and 13–14.
