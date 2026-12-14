
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from decide import QUEUES


# Project folders
ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "val"


# 1. Read CSV files
def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# --predict: route the frozen test and both field samples with the SAVED
# model and config/baseline.json. No retraining and no scoring here; the
# frozen test is scored only once, with client/accept.py test.
parser = argparse.ArgumentParser()
parser.add_argument("--predict", action="store_true")
args = parser.parse_args()

if args.predict:

    import decide

    vectorizer = joblib.load(MODELS / "tfidf.joblib")
    model = joblib.load(MODELS / "logreg.joblib")
    queue_matrix = joblib.load(MODELS / "queue_matrix.joblib")

    config = json.loads((ROOT / "config" / "baseline.json").read_text())
    tau = np.array([config["tau"][queue] for queue in QUEUES])

    jobs = {
        ROOT / "data" / "frozen_test.csv": ROOT / "results" / "final" / "baseline.csv",
        ROOT / "data" / "field_a.csv": ROOT / "results" / "field" / "a_baseline.csv",
        ROOT / "data" / "field_b.csv": ROOT / "results" / "field" / "b_baseline.csv",
    }

    for source, output in jobs.items():

        rows = read_csv(source)

        # same steps as route.py: 77 intents -> 7 queues -> decide
        queue_probs = model.predict_proba(
            vectorizer.transform([row["text"] for row in rows])
        ) @ queue_matrix

        decisions = decide.decide(
            queue_probs, tau, config["phi_route"], config["phi_human"]
        )

        output.parent.mkdir(parents=True, exist_ok=True)

        with open(output, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "queue", "confidence"])
            for row, d, q in zip(rows, decisions, queue_probs):
                queue = "HUMAN" if d == -1 else QUEUES[d]
                writer.writerow([row["id"], queue, f"{q.max():.4f}"])

        print(f"{source.name}: {len(rows)} predictions saved to {output}")

    raise SystemExit


# 2. Read intent-to-queue mapping
mapping_rows = read_csv(ROOT / "client" / "intent_to_queue.csv")

intent_mapping = {
    row["intent"]: row["queue"]
    for row in mapping_rows
}


# 3. Read training data
train = read_csv(ROOT / "data" / "splits" / "train.csv")

texts = [row["text"] for row in train]
intents = [row["intent"] for row in train]


# 4. Convert text into TF-IDF features
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2,
    lowercase=True
)

X_train = vectorizer.fit_transform(texts)


# 5. Train Logistic Regression
model = LogisticRegression(
    max_iter=2000,
    C=1.0,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, intents)


# 6. Create intent-to-queue matrix
queue_matrix = np.zeros((len(model.classes_), len(QUEUES)))

for i, intent in enumerate(model.classes_):
    queue = intent_mapping[intent]
    queue_index = QUEUES.index(queue)

    queue_matrix[i, queue_index] = 1


# 7. Save trained objects
MODELS.mkdir(exist_ok=True)

joblib.dump(vectorizer, MODELS / "tfidf.joblib")
joblib.dump(model, MODELS / "logreg.joblib")
joblib.dump(queue_matrix, MODELS / "queue_matrix.joblib")


# 8. Generate probabilities for train and validation
for split in ["train", "val"]:

    rows = read_csv(ROOT / "data" / "splits" / f"{split}.csv")

    messages = [row["text"] for row in rows]

    # Convert messages using the SAVED vocabulary
    X = vectorizer.transform(messages)

    # Predict probabilities for 77 intents
    intent_probs = model.predict_proba(X)

    # Combine intent probabilities into 7 queue probabilities
    queue_probs = intent_probs @ queue_matrix

    # Save probabilities and actual labels
    RESULTS.mkdir(parents=True, exist_ok=True)

    np.savez(
        RESULTS / f"probs_baseline_{split}.npz",
        q=queue_probs,
        ids=np.array([row["id"] for row in rows]),
        gold=np.array([row["queue"] for row in rows]),
        intent=np.array([row["intent"] for row in rows])
    )

    print(f"{split}: saved probabilities with shape {queue_probs.shape}")


# 9. Calculate 77-intent accuracy on validation data
val = read_csv(ROOT / "data" / "splits" / "val.csv")

val_texts = [row["text"] for row in val]
val_intents = np.array([row["intent"] for row in val])

X_val = vectorizer.transform(val_texts)

probabilities = model.predict_proba(X_val)

predicted_intents = model.classes_[probabilities.argmax(axis=1)]

# Ignore out-of-scope messages for intent accuracy
mask = val_intents != "out_of_scope"

accuracy = (predicted_intents[mask] == val_intents[mask]).mean()

print(f"Validation intent accuracy: {accuracy:.2%}")
