
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import decide
from decide import QUEUES


ROOT = Path(__file__).resolve().parent.parent

# Search with a safety margin below the official 3% misroute cap
MISROUTE_TARGET = 0.025

# Stay one fraud leak below the allowed limit
FRAUD_SLACK = 1


# 1. Load saved probabilities
def load_data(path):
    data = np.load(path, allow_pickle=True)

    q_probs = data["q"]
    gold = data["gold"]

    return q_probs, gold


# 2. Calculate routing performance
def evaluate(q_probs, gold, tau, phi_route, phi_human):

    decisions = decide.decide(
        q_probs, tau, phi_route, phi_human
    )

    return decide.terms(decisions, gold)


# 3. Check whether all business conditions are satisfied
def is_valid(result):

    checks = decide.passes(result)

    return (
        checks["oos"]
        and checks["auto"]
        and checks["cost"]
        and result["mis_rate"] <= MISROUTE_TARGET
        and result["fraud_missed"] <= max(
            0, result["fraud_limit"] - FRAUD_SLACK
        )
    )


# 4. Stage 1: Find the best common threshold
def find_global_threshold(q_probs, gold):

    best = None

    route_values = [1.1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    human_values = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    thresholds = np.arange(0.30, 1.00, 0.01)

    for phi_route in route_values:

        for phi_human in human_values:

            if phi_human >= phi_route:
                continue

            for threshold in thresholds:

                # Give every queue the same threshold
                tau = np.full(len(QUEUES), threshold)

                result = evaluate(
                    q_probs, gold, tau,
                    phi_route, phi_human
                )

                # Keep the valid combination with lowest cost
                if is_valid(result):

                    if best is None or result["cost"] < best["result"]["cost"]:

                        best = {
                            "result": result,
                            "threshold": threshold,
                            "phi_route": phi_route,
                            "phi_human": phi_human
                        }

    return best


# 5. Stage 2: Improve each queue's threshold separately
def improve_queue_thresholds(
    q_probs, gold, threshold, phi_route, phi_human
):

    tau = np.full(len(QUEUES), threshold)

    steps = [0.05, 0.02, 0.01]

    improved = True

    while improved:

        improved = False

        for i in range(len(QUEUES)):

            for step in steps:

                new_tau = tau.copy()

                # Lower one queue's threshold
                new_tau[i] = max(0.05, new_tau[i] - step)

                result = evaluate(
                    q_probs, gold, new_tau,
                    phi_route, phi_human
                )

                current = evaluate(
                    q_probs, gold, tau,
                    phi_route, phi_human
                )

                if is_valid(result) and result["cost"] < current["cost"]:

                    tau = new_tau
                    improved = True
                    break

    return tau


# 6. Draw the trade-off chart
def draw_chart(q_probs, gold, tau, phi_route, phi_human, name):

    thresholds = np.arange(0.05, 1.00, 0.01)

    auto_values = []
    misroute_values = []
    fraud_values = []

    for threshold in thresholds:

        same_tau = np.full(len(QUEUES), threshold)

        result = evaluate(
            q_probs, gold, same_tau,
            phi_route, phi_human
        )

        auto_values.append(result["auto_share"] * 100)
        misroute_values.append(result["mis_rate"] * 100)
        fraud_values.append(result["fraud_missed"])

    final_result = evaluate(
        q_probs, gold, tau, phi_route, phi_human
    )

    fig, ax1 = plt.subplots(figsize=(9, 5))

    ax1.plot(thresholds, auto_values, label="Automatic routing %")
    ax1.plot(thresholds, misroute_values, label="Misroute %")

    ax1.axhline(70, linestyle="--", label="70% automation limit")
    ax1.axhline(3, linestyle="--", label="3% misroute limit")

    ax1.set_xlabel("Probability threshold")
    ax1.set_ylabel("Percentage")

    ax2 = ax1.twinx()

    ax2.plot(thresholds, fraud_values, label="Fraud missed")
    ax2.axhline(final_result["fraud_limit"], linestyle="--")

    ax2.set_ylabel("Number of missed fraud messages")

    ax1.set_title(f"Routing trade-off: {name}")

    fig.tight_layout()

    output = ROOT / "results" / "val" / f"tradeoff_{name}.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output, dpi=120)
    plt.close(fig)

    print("Chart saved:", output)


# 7. Main program
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--probs", required=True)
    parser.add_argument("--name", required=True)

    args = parser.parse_args()

    # Load validation probabilities
    q_probs, gold = load_data(args.probs)

    print("Total validation messages:", len(gold))

    # Stage 1
    best = find_global_threshold(q_probs, gold)

    if best is None:
        print("No valid threshold combination found.")
        return

    threshold = best["threshold"]
    phi_route = best["phi_route"]
    phi_human = best["phi_human"]

    print("\nStage 1: Global threshold")
    print("Threshold:", threshold)
    print("Fraud route threshold:", phi_route)
    print("Human review threshold:", phi_human)

    # Stage 2
    tau = improve_queue_thresholds(
        q_probs, gold, threshold,
        phi_route, phi_human
    )

    final_result = evaluate(
        q_probs, gold, tau,
        phi_route, phi_human
    )

    print("\nStage 2: Individual queue thresholds")

    for queue, value in zip(QUEUES, tau):
        print(queue, ":", round(value, 2))

    print("\nFinal performance")
    print("Automation:", f"{final_result['auto_share']:.1%}")
    print("Misroute rate:", f"{final_result['mis_rate']:.2%}")
    print("Fraud missed:", final_result["fraud_missed"])
    print("Total cost per 1,000:", round(final_result["cost"]))

    # Save selected thresholds
    config = {
        "tau": {
            queue: round(float(value), 3)
            for queue, value in zip(QUEUES, tau)
        },
        "phi_route": phi_route,
        "phi_human": phi_human,
        "chosen_on": "validation",
        "seed": 42
    }

    output = ROOT / "config" / f"{args.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(json.dumps(config, indent=2) + "\n")

    print("\nConfiguration saved:", output)

    # Draw chart
    draw_chart(
        q_probs, gold, tau,
        phi_route, phi_human, args.name
    )


if __name__ == "__main__":
    main()
