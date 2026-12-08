import csv
import re
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

# 1. Define paths and settings
ROOT = Path(__file__).resolve().parent.parent # Roots to main repo-starter folder
SEED = 42
VAL_FRACTION = 0.2


# 2. Read CSV file
def read_csv(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# 3. Write data into CSV file
def write_csv(file_path, rows):
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", newline="", encoding="utf-8") as file:
        
        writer = csv.DictWriter(
            file,
            fieldnames=["id", "text", "intent", "queue"]
        )

        writer.writeheader()
        writer.writerows(rows)


# 4. Normalize text for duplicate checking
def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def main():

    # STEP 1: Read intent-to-queue mapping
    mapping_rows = read_csv(
        ROOT / "client" / "intent_to_queue.csv"
    )

    intent_to_queue = {}

    for row in mapping_rows:
        intent_to_queue[row["intent"]] = row["queue"]


    # STEP 2: Read banking messages
    rows = read_csv(
        ROOT / "data" / "raw" / "banking77_train.csv"
    )

    texts = []
    intents = []

    for row in rows:
        texts.append(row["text"])
        intents.append(row["category"])


    # STEP 3: Check whether every intent has a queue
    for intent in intents:
        if intent not in intent_to_queue:
            raise ValueError(f"Queue not found for {intent}")


    # STEP 4: Split data into training and validation
    train_indices, val_indices = train_test_split(
        range(len(rows)),
        test_size=VAL_FRACTION,
        random_state=SEED,
        stratify=intents
    )


    # STEP 5: Create training dataset
    train_data = []

    for i in sorted(train_indices):

        train_data.append({
            "id": f"R{len(train_data) + 1:05d}",
            "text": texts[i],
            "intent": intents[i],
            "queue": intent_to_queue[intents[i]]
        })


    # STEP 6: Create validation dataset
    val_data = []

    for i in sorted(val_indices):

        val_data.append({
            "id": f"V{len(val_data) + 1:05d}",
            "text": texts[i],
            "intent": intents[i],
            "queue": intent_to_queue[intents[i]]
        })


    # STEP 7: Add out-of-scope messages to validation
    oos_rows = read_csv(
        ROOT / "data" / "oos_val.csv"
    )

    for row in oos_rows:

        val_data.append({
            "id": f"O{len(val_data) + 1:05d}",
            "text": row["text"],
            "intent": "out_of_scope",
            "queue": "OUT_OF_SCOPE"
        })


    # STEP 8: Remove validation duplicates found in training
    train_texts = set()

    for row in train_data:
        train_texts.add(normalize(row["text"]))

    clean_val_data = []

    for row in val_data:

        if normalize(row["text"]) not in train_texts:
            clean_val_data.append(row)

    dropped = len(val_data) - len(clean_val_data)

    val_data = clean_val_data


    # STEP 9: Save CSV files
    write_csv(
        ROOT / "data" / "splits" / "train.csv",
        train_data
    )

    write_csv(
        ROOT / "data" / "splits" / "val.csv",
        val_data
    )


    # STEP 10: Display dataset information
    print("Training rows:", len(train_data))
    print("Validation rows:", len(val_data))
    print("Duplicate validation rows removed:", dropped)


    # STEP 11: Count messages per queue
    queue_counts = Counter(
        row["queue"] for row in train_data
    )

    print("\nMessages per queue:")

    for queue, count in queue_counts.items():
        print(queue, count)


if __name__ == "__main__":
    main()