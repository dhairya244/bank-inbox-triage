
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
import decide
from decide import QUEUES

ROOT = Path(__file__).resolve().parent.parent


def main():

    # 1. Read command-line arguments
    parser = argparse.ArgumentParser()

    parser.add_argument("--probs", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--out", default="docs/ERROR_SHEET.csv")

    args = parser.parse_args()

    # 2. Load cached predictions
    data = np.load(args.probs, allow_pickle=True)

    q = data["q"]
    ids = data["ids"]
    gold = data["gold"]

    # 3. Load routing thresholds
    with open(args.config) as f:
        config = json.load(f)

    tau = np.array([config["tau"][queue] for queue in QUEUES])

    predictions = decide.decide(
        q,
        tau,
        config["phi_route"],
        config["phi_human"]
    )

    # 4. Load original ticket messages
    split_file = ROOT / "data" / "splits" / f"{args.split}.csv"

    with open(split_file, encoding="utf-8") as f:
        rows = {
            row["id"]: row
            for row in csv.DictReader(f)
        }

    # 5. Collect incorrect automatic routes
    mistakes = []

    for i, ticket_id in enumerate(ids):

        predicted_index = predictions[i]

        # Ignore tickets sent to HUMAN
        if predicted_index == -1:
            continue

        predicted_queue = QUEUES[predicted_index]
        actual_queue = gold[i]

        # Ignore correct predictions
        if predicted_queue == actual_queue:
            continue

        ticket = rows.get(ticket_id, {})

        mistakes.append({
            "id": ticket_id,
            "text": ticket.get("text", ""),
            "true_queue": actual_queue,
            "true_intent": ticket.get("intent", ""),
            "pred_queue": predicted_queue,
            "confidence": round(float(q[i].max()), 3),
            "fraud_leak": "YES" if actual_queue == "FRAUD" else "",
            "cause": ""
        })

    # 6. Fraud mistakes first, then highest confidence
    mistakes.sort(
        key=lambda x: (
            x["fraud_leak"] != "YES",
            -x["confidence"]
        )
    )

    selected = mistakes[:args.n]

    # 7. Save selected mistakes to CSV
    output_file = ROOT / args.out
    output_file.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "id", "text", "true_queue", "true_intent",
        "pred_queue", "confidence", "fraud_leak", "cause"
    ]

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(selected)

    # 8. Display summary
    fraud_count = sum(
        row["fraud_leak"] == "YES"
        for row in selected
    )

    print("Error sheet created:", output_file)
    print("Selected mistakes:", len(selected))
    print("Fraud leaks:", fraud_count)
    print("Total automatic misroutes:", len(mistakes))

    # 9. Show most common confusion pairs
    confusion = Counter(
        (row["true_queue"], row["pred_queue"])
        for row in mistakes
    )

    print("\nTop confusion pairs:")

    for (actual, predicted), count in confusion.most_common(6):
        print(actual, "->", predicted, ":", count)


if __name__ == "__main__":
    main()
