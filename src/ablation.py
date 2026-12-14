
import csv
import re
from pathlib import Path

import numpy as np

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

import decide
from decide import QUEUES


# ==================================================
# 1. SETTINGS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

FIXED_THRESHOLD = 0.36
FIXED_PHI_ROUTE = 1.1
FIXED_PHI_HUMAN = 0.0

SUFFIXES = ("ing", "ed", "ly", "es", "s")


# ==================================================
# 2. LOAD DATA
# ==================================================

def read_csv(path):

    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


train = read_csv(ROOT / "data/splits/train.csv")
val = read_csv(ROOT / "data/splits/val.csv")

mapping_data = read_csv(ROOT / "client/intent_to_queue.csv")

intent_mapping = {
    row["intent"]: row["queue"]
    for row in mapping_data
}

# Remove OOS from normal training data
train = [
    row for row in train
    if row["intent"] != "out_of_scope"
]

train_texts = [row["text"] for row in train]
val_texts = [row["text"] for row in val]

train_intents = [row["intent"] for row in train]

actual_queues = np.array([
    row["queue"] for row in val
])


# ==================================================
# 3. TEXT CLEANING (T11)
# ==================================================

def clean_text(text):

    words = re.findall(r"[a-z0-9']+", text.lower())

    cleaned_words = []

    for word in words:

        # Remove English stopwords
        if word in ENGLISH_STOP_WORDS:
            continue

        # Simple suffix removal
        for suffix in SUFFIXES:

            if len(word) > len(suffix) + 2 and word.endswith(suffix):
                word = word[:-len(suffix)]
                break

        cleaned_words.append(word)

    return " ".join(cleaned_words)


# ==================================================
# 4. WORD TF-IDF
# ==================================================

def create_word_vectorizer():

    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2
    )


# ==================================================
# 5. TRAIN INTENT MODEL
#    Used by REFERENCE, T11, T13 and T14
# ==================================================

def train_intent_model(
    vectorizer,
    texts,
    intents,
    validation_texts
):

    # Learn vocabulary and convert training messages
    X_train = vectorizer.fit_transform(texts)

    # Train Logistic Regression
    model = LogisticRegression(
        max_iter=2000,
        random_state=SEED
    )

    model.fit(X_train, intents)

    # Predict probabilities for validation messages
    intent_probabilities = model.predict_proba(
        vectorizer.transform(validation_texts)
    )

    # Create matrix: intents -> queues
    queue_matrix = np.zeros(
        (len(model.classes_), len(QUEUES))
    )

    for i, intent in enumerate(model.classes_):

        # IMPORTANT: OOS does not belong to any queue
        if intent == "out_of_scope":
            continue

        queue = intent_mapping[intent]

        queue_index = QUEUES.index(queue)

        queue_matrix[i, queue_index] = 1

    # Combine intent probabilities into queue probabilities
    queue_probabilities = intent_probabilities @ queue_matrix

    return queue_probabilities, X_train.shape[1]


# ==================================================
# 6. DIRECT 7-QUEUE MODEL (T12)
# ==================================================

def train_direct_queue_model():

    # Convert training intents into queue labels
    train_queues = [
        intent_mapping[intent]
        for intent in train_intents
    ]

    vectorizer = create_word_vectorizer()

    X_train = vectorizer.fit_transform(train_texts)

    model = LogisticRegression(
        max_iter=2000,
        random_state=SEED
    )

    model.fit(X_train, train_queues)

    probabilities = model.predict_proba(
        vectorizer.transform(val_texts)
    )

    # Reorder probability columns to match QUEUES
    column_order = [
        list(model.classes_).index(queue)
        for queue in QUEUES
    ]

    probabilities = probabilities[:, column_order]

    return probabilities, X_train.shape[1]


# ==================================================
# 7. FIXED RULE EVALUATION
# ==================================================

def evaluate_fixed(probabilities):

    thresholds = np.full(
        len(QUEUES),
        FIXED_THRESHOLD
    )

    decisions = decide.decide(
        probabilities,
        thresholds,
        FIXED_PHI_ROUTE,
        FIXED_PHI_HUMAN
    )

    return decide.terms(
        decisions,
        actual_queues
    )


# ==================================================
# 8. OWN BEST THRESHOLD SEARCH
# ==================================================

def find_own_best(probabilities):

    best_result = None

    for phi_route in [1.1, 0.5, 0.3]:

        for phi_human in [0.1, 0.15, 0.2]:

            if phi_human >= phi_route:
                continue

            for threshold in np.arange(0.10, 1.00, 0.01):

                thresholds = np.full(
                    len(QUEUES),
                    threshold
                )

                decisions = decide.decide(
                    probabilities,
                    thresholds,
                    phi_route,
                    phi_human
                )

                result = decide.terms(
                    decisions,
                    actual_queues
                )

                # Check all acceptance conditions
                if all(decide.passes(result).values()):

                    if (
                        best_result is None
                        or result["cost"] < best_result["cost"]
                    ):
                        best_result = result
                        best_result["settings"] = (threshold, phi_route, phi_human)

    return best_result


# ==================================================
# 9. PRINT RESULTS
# ==================================================

def show_results(name, probabilities, feature_count):

    fixed = evaluate_fixed(probabilities)

    best = find_own_best(probabilities)

    print("\n" + "=" * 60)

    print(name)

    print("Number of features:", feature_count)

    print("\nFIXED RULE")

    print("Automation:", f"{fixed['auto_share']:.1%}")
    print("Misroute rate:", f"{fixed['mis_rate']:.2%}")
    print("Fraud missed:", fixed["fraud_missed"])
    print("Cost:", f"Rs {fixed['cost']:,.0f}")

    print("\nOWN BEST")

    if best is not None:

        print("Automation:", f"{best['auto_share']:.1%}")
        print("Misroute rate:", f"{best['mis_rate']:.2%}")
        print("Fraud missed:", best["fraud_missed"])
        print("OOS auto:", best["oos_auto"])
        print("Cost:", f"Rs {best['cost']:,.0f}")

    else:

        print("No threshold satisfies all acceptance conditions")


def save_predictions(probabilities, out_name):

    # write the own-best decisions as a file client/accept.py can score
    threshold, phi_route, phi_human = find_own_best(probabilities)["settings"]

    decisions = decide.decide(
        probabilities,
        np.full(len(QUEUES), threshold),
        phi_route,
        phi_human
    )

    out = ROOT / "results" / "val" / out_name

    with open(out, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "queue", "confidence"])
        for row, d, p in zip(val, decisions, probabilities):
            queue = "HUMAN" if d == -1 else QUEUES[d]
            writer.writerow([row["id"], queue, f"{p.max():.4f}"])

    print(f"saved {out_name} (threshold {threshold:.2f}, "
          f"phi_route {phi_route}, phi_human {phi_human})")


# ==================================================
# 10. REFERENCE MODEL
# ==================================================

print("\nREFERENCE MODEL")

q, features = train_intent_model(
    create_word_vectorizer(),
    train_texts,
    train_intents,
    val_texts
)

show_results(
    "REFERENCE: Raw text + word TF-IDF",
    q,
    features
)

reference_fraud_misses = evaluate_fixed(q)["fraud_missed"]

# DEC-003 "before" file
save_predictions(q, "dec003_before.csv")


# ==================================================
# 11. T11: STOPWORD REMOVAL + STEMMING
# ==================================================

print("\nT11: TEXT CLEANING")

clean_train = [
    clean_text(text) for text in train_texts
]

clean_val = [
    clean_text(text) for text in val_texts
]

q, features = train_intent_model(
    create_word_vectorizer(),
    clean_train,
    train_intents,
    clean_val
)

show_results(
    "T11: Stopword removal + stemming",
    q,
    features
)

clean_fraud_misses = evaluate_fixed(q)["fraud_missed"]


# Check whether negation words are present
raw_vectorizer = create_word_vectorizer()
raw_vectorizer.fit(train_texts)

clean_vectorizer = create_word_vectorizer()
clean_vectorizer.fit(clean_train)

raw_vocabulary = set(raw_vectorizer.vocabulary_)
clean_vocabulary = set(clean_vectorizer.vocabulary_)

probes = ["not", "no", "not recognise", "did not", "don"]

print("\nNEGATION FEATURE CHECK")

print("Raw text:", [
    word for word in probes
    if word in raw_vocabulary
])

print("Cleaned text:", [
    word for word in probes
    if word in clean_vocabulary
])

print(
    "Fraud misses:",
    reference_fraud_misses,
    "->",
    clean_fraud_misses
)


# ==================================================
# 12. T12: DIRECT 7-QUEUE PREDICTION
# ==================================================

print("\nT12: DIRECT QUEUE MODEL")

q, features = train_direct_queue_model()

show_results(
    "T12: Direct 7-queue prediction",
    q,
    features
)


# ==================================================
# 13. T13: WORD + CHARACTER TF-IDF
# ==================================================

print("\nT13: CHARACTER FEATURES")

combined_vectorizer = FeatureUnion([

    (
        "word",
        create_word_vectorizer()
    ),

    (
        "character",
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=3
        )
    )

])

q, features = train_intent_model(
    combined_vectorizer,
    train_texts,
    train_intents,
    val_texts
)

show_results(
    "T13: Word + character TF-IDF",
    q,
    features
)


# ==================================================
# 14. T14: EXPLICIT OOS AS 78TH CLASS
# ==================================================

print("\nT14: OUT OF SCOPE CLASS")

oos_data = read_csv(
    ROOT / "data/oos_train.csv"
)

oos_texts = [
    row["text"] for row in oos_data
]

all_train_texts = train_texts + oos_texts

all_train_intents = train_intents + [
    "out_of_scope"
] * len(oos_texts)

q, features = train_intent_model(
    create_word_vectorizer(),
    all_train_texts,
    all_train_intents,
    val_texts
)

show_results(
    "T14: Explicit OOS as 78th class",
    q,
    features
)

# DEC-003 "after" file
save_predictions(q, "dec003_after.csv")


# ==================================================
# 15. FINISHED
# ==================================================

print("\n" + "=" * 60)
print("ALL ABLATION EXPERIMENTS COMPLETED")
print("=" * 60)
