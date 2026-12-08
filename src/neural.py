import csv
import re
from pathlib import Path

import torch
from torch import nn

# Project folders
ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
RAW_TRAIN = ROOT / "data" / "raw" / "banking77_train.csv"

SEED = 42
OVERFIT_N = 100
EMBED_DIM = 32

torch.manual_seed(SEED)


# 1. Read training rows: the real split once it exists, else a raw sample
train_path = SPLITS / "train.csv"

if train_path.exists():
    with open(train_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    texts = [row["text"] for row in rows]
    labels = [row["intent"] for row in rows]
else:
    with open(RAW_TRAIN, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    texts = [row["text"] for row in rows]
    labels = [row["category"] for row in rows]

texts = texts[:OVERFIT_N]
labels = labels[:OVERFIT_N]


# 2. Tokenise: lower-case words, punctuation stripped
token_lists = []

for text in texts:
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    token_lists.append(tokens)


# 3. Build a word-to-id vocabulary from the tokens
vocab = {"<unk>": 0}

for tokens in token_lists:
    for word in tokens:
        if word not in vocab:
            vocab[word] = len(vocab)


# 4. Build the class list and the label-to-id mapping
classes = sorted(set(labels))
label_to_id = {c: i for i, c in enumerate(classes)}


# 5. Turn tokens and labels into the tensors nn.EmbeddingBag expects
id_lists = []

for tokens in token_lists:
    ids = [vocab.get(w, 0) for w in tokens] or [0]
    id_lists.append(torch.tensor(ids))

lengths = [len(ids) for ids in id_lists]
offsets = torch.tensor([0] + lengths[:-1]).cumsum(0)
flat_ids = torch.cat(id_lists)
y = torch.tensor([label_to_id[l] for l in labels])


# 6. A small EmbeddingBag classifier (Foundations 2: mean of word vectors, then one linear layer)
embed = nn.EmbeddingBag(len(vocab), EMBED_DIM, mode="mean")
linear = nn.Linear(EMBED_DIM, len(classes))

optimiser = torch.optim.Adam(list(embed.parameters()) + list(linear.parameters()), lr=0.01)
loss_fn = nn.CrossEntropyLoss()


# 7. Sanity check: this tiny model must be able to overfit a small sample.
# If training loss does not fall close to zero, the training loop itself is
# broken and the data audit is pointless until this is fixed.
print(f"Overfit sanity check: {OVERFIT_N} messages, vocab {len(vocab)}, {len(classes)} classes")

for epoch in range(1, 31):
    optimiser.zero_grad()
    out = linear(embed(flat_ids, offsets))
    loss = loss_fn(out, y)
    loss.backward()
    optimiser.step()
    acc = (out.argmax(1) == y).float().mean().item()
    print(f"epoch {epoch:2d}  loss {loss.item():.4f}  train acc {acc:.2%}")

print(f"\nDone. Final loss {loss.item():.4f}, final train accuracy {acc:.2%}.")
print("Expect accuracy to approach 100% on this tiny set; if it does not, the loop is broken.")
