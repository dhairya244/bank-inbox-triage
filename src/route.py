
import argparse
import csv
import json
from pathlib import Path
import numpy as np

import decide
from decide import QUEUES


# Step 1: Get file paths from the user
parser = argparse.ArgumentParser()

parser.add_argument("--probs", required=True)
parser.add_argument("--config", required=True)
parser.add_argument("--out", required=True)

args = parser.parse_args()


# Step 2: Load saved probabilities
data = np.load(args.probs, allow_pickle=True)

q = data["q"]
ids = data["ids"]
gold = data["gold"]


# Step 3: Load the selected thresholds
config = json.loads(Path(args.config).read_text())

tau = np.array([
    config["tau"][queue]
    for queue in QUEUES
])

phi_route = config["phi_route"]
phi_human = config["phi_human"]


# Step 4: Make routing decisions
decisions = decide.decide(
    q,
    tau,
    phi_route,
    phi_human
)


# Step 5: Save predictions into a CSV file
output_file = Path(args.out)
output_file.parent.mkdir(parents=True, exist_ok=True)

with open(output_file, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow(["id", "queue", "confidence"])

    for i in range(len(ids)):

        if decisions[i] == -1:
            queue = "HUMAN"
        else:
            queue = QUEUES[decisions[i]]

        confidence = q[i].max()

        writer.writerow([
            ids[i],
            queue,
            f"{confidence:.4f}"
        ])


# Step 6: Evaluate predictions
metrics = decide.terms(decisions, gold)

print("Routing performance")

print("Total tickets:", metrics["n"])
print("Automatically routed:", metrics["auto"])
print("Misrouted tickets:", metrics["mis"])
print("Fraud missed:", metrics["fraud_missed"])
print("OOS automatically routed:", metrics["oos_auto"])
print("Cost:", metrics["cost"])
