
import csv
import re
from pathlib import Path

# 1. Project folder
ROOT = Path(__file__).resolve().parent.parent


# 2. Load keyword rules
def load_rules():

    file_path = ROOT / "client" / "keyword_rules.csv"

    with open(file_path, encoding="utf-8") as file:
        rules = list(csv.DictReader(file))

    # Sort rules by order
    rules.sort(key=lambda r: int(r["order"]))

    return rules


# 3. Check customer message against rules
def route(text, rules):

    for rule in rules:

        pattern = re.compile(rule["pattern"], re.IGNORECASE)

        if pattern.search(text):
            return rule["queue"], 1.0

    # No rule matched
    return "HUMAN", 0.0


# 4. Read validation dataset
gold_path = ROOT / "data" / "splits" / "val.csv"

with open(gold_path, encoding="utf-8") as file:
    messages = list(csv.DictReader(file))


# 5. Load rules
rules = load_rules()


# 6. Apply rules to every customer message
results = []

for row in messages:

    queue, confidence = route(row["text"], rules)

    results.append({
        "id": row["id"],
        "queue": queue,
        "confidence": confidence
    })


# 7. Save predictions
output_path = ROOT / "results" / "val" / "keyword.csv"

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["id", "queue", "confidence"]
    )

    writer.writeheader()
    writer.writerows(results)


print("Predictions saved successfully!")
