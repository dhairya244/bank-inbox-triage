import numpy as np

QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
HUMAN = "HUMAN"
OOS = "OUT_OF_SCOPE"
FRAUD_IDX = QUEUES.index("FRAUD")

COST_MISROUTE = 40
COST_HUMAN = 12
COST_FRAUD_MISSED = 2000


def decide(q_probs, tau, phi_route, phi_human):

    # Find the queue with the highest probability
    best_queue = q_probs.argmax(axis=1)
    best_prob = q_probs.max(axis=1)

    # Get FRAUD probability for every message
    fraud_prob = q_probs[:, FRAUD_IDX]

    # Initially send every message to HUMAN (-1)
    decisions = np.full(len(q_probs), -1, dtype=int)

    # Route messages when their confidence crosses the queue threshold
    confident = best_prob >= tau[best_queue]
    decisions[confident] = best_queue[confident]

    # Possible fraud goes to HUMAN
    if phi_human > 0:
        decisions[fraud_prob >= phi_human] = -1

    # Clear fraud goes directly to FRAUD
    if phi_route <= 1.0:
        decisions[fraud_prob >= phi_route] = FRAUD_IDX

    return decisions


def terms(decisions, gold_queue):

    # Convert numeric predictions into queue names
    predicted = np.array([
        HUMAN if d == -1 else QUEUES[d]
        for d in decisions
    ])

    # Identify automatically routed messages
    auto = predicted != HUMAN

    # Count incorrect automatic routing
    misrouted = auto & (predicted != gold_queue)

    # Identify actual FRAUD and OOS messages
    fraud = gold_queue == "FRAUD"
    oos = gold_queue == OOS

    # Count fraud messages routed to the wrong queue
    fraud_missed = fraud & auto & (predicted != "FRAUD")

    # Count OOS messages automatically routed
    oos_auto = oos & auto

    # Count total messages and routing results
    total = len(gold_queue)
    auto_count = int(auto.sum())
    mis_count = int(misrouted.sum())
    human_count = int((~auto).sum())

    fraud_count = int(fraud.sum())
    fraud_missed_count = int(fraud_missed.sum())

    oos_count = int(oos.sum())
    oos_auto_count = int(oos_auto.sum())

    # Calculate total cost per 1,000 messages
    total_cost = (
        mis_count * COST_MISROUTE
        + human_count * COST_HUMAN
        + fraud_missed_count * COST_FRAUD_MISSED
    ) / total * 1000

    # Calculate allowed fraud and OOS routing limits
    fraud_limit = int(fraud_count * 4 / 240)
    oos_limit = int(oos_count * 30 / 300)

    return {
        "n": total,
        "auto": auto_count,
        "mis": mis_count,
        "fraud": fraud_count,
        "fraud_missed": fraud_missed_count,
        "oos": oos_count,
        "oos_auto": oos_auto_count,
        "humans": human_count,
        "cost": total_cost,
        "auto_share": auto_count / total,
        "mis_rate": mis_count / auto_count if auto_count else 0.0,
        "fraud_limit": fraud_limit,
        "oos_limit": oos_limit,
    }


def passes(t):

    return {
        "fraud": t["fraud_missed"] <= t["fraud_limit"],
        "oos": t["oos_auto"] <= t["oos_limit"],
        "misroute": t["mis_rate"] <= 0.03 + 1e-12,
        "auto": t["auto_share"] >= 0.70 - 1e-12,
        "cost": t["cost"] < 12000,
    }
