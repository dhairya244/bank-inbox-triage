"""Route messages with the saved model, preferring v2 when it is available.

  python src/predict.py --text "My ATM Card is not working"
  python src/predict.py --data data/frozen_test.csv --out results/final/neural.csv

Falls back to models/final_model.pt when models/final_model_v2.pt is absent.
Input CSV needs the columns id,text. Output columns: id,queue,confidence.
"""
import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parent.parent
QUEUES = ['FRAUD', 'CARDS', 'CHARGES', 'TRANSFERS', 'TOPUPS', 'ACCOUNT', 'CASH']
HUMAN, PAD, UNK = 'HUMAN', 0, 1


# the two network classes, same as in neural.ipynb
class Baseline2(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hidden=128, n_out=78):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_out)

    def forward(self, x, lengths):
        _, (h, _) = self.lstm(pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False))
        return self.out(h[-1])


class EmbLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden=128, dense=(256, 128), dropout=0.5, emb_dropout=0.25, n_out=78):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.emb_drop = nn.Dropout(emb_dropout)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dense = nn.Sequential(nn.Linear(4 * hidden, dense[0]), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(dense[0], dense[1]), nn.ReLU(), nn.Dropout(dropout))
        self.out = nn.Linear(dense[1], n_out)

    def forward(self, x, lengths):
        e = self.emb_drop(self.emb(x))
        out, _ = self.lstm(pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False))
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != PAD).unsqueeze(-1)
        mean = (out * mask).sum(1) / lengths.unsqueeze(1).float()
        mx = out.masked_fill(~mask, -1e4).max(1).values
        return self.out(self.dense(torch.cat([mx, mean], 1)))


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def load(path):
    b = torch.load(path, weights_only=False)          # only load bundles your own team made
    if b['kind'] == 'tfidf_lr':
        from nltk.stem import PorterStemmer
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        stem = PorterStemmer()
        prep = (lambda t: ' '.join(stem.stem(w) for w in re.findall(r'[a-z]+', t.lower()) if w not in ENGLISH_STOP_WORDS)) \
            if b['cleaned'] else (lambda t: t)

        def queue_probs(texts):
            return b['clf'].predict_proba(b['vec'].transform([prep(t) for t in texts])) @ b['Q']
        return b, queue_probs

    if b['kind'] == 'ensemble':
        from scipy.sparse import hstack

        weight = b['neural_weight']
        members = []
        if weight > 0:
            for member in b['members']:
                init = member['init']
                net = EmbLSTM(init['vocab_size'], init['emb_dim'])
                net.load_state_dict(member['state_dict'])
                net.eval()
                members.append(net)

        def encode(texts):
            return [[b['word2id'].get(word, UNK) for word in tokenize(text)] or [UNK]
                    for text in texts]

        @torch.no_grad()
        def queue_probs(texts, bs=512):
            class_probs = None
            if members:
                seqs = [torch.tensor(ids) for ids in encode(texts)]
                member_probs = []
                for net in members:
                    logits = torch.cat([
                        net(
                            pad_sequence(seqs[i:i + bs], batch_first=True, padding_value=PAD),
                            torch.tensor([len(s) for s in seqs[i:i + bs]])
                        )
                        for i in range(0, len(seqs), bs)
                    ])
                    member_probs.append(F.softmax(logits, 1).numpy())
                class_probs = np.mean(member_probs, axis=0)

            if weight < 1:
                features = hstack([
                    b['word_vec'].transform(texts),
                    b['char_vec'].transform(texts)
                ]).tocsr()
                tfidf_probs = b['lr'].predict_proba(features)
                class_probs = (tfidf_probs if class_probs is None else
                               weight * class_probs + (1 - weight) * tfidf_probs)

            return class_probs @ b['Q']

        return b, queue_probs

    V, D = b['init']['vocab_size'], b['init']['emb_dim']
    net = Baseline2(V, D) if b['kind'] == 'Baseline2' else EmbLSTM(V, D)
    net.load_state_dict(b['state_dict'])
    net.eval()
    if b['word2id'] is not None:
        to_ids = lambda texts: [[b['word2id'].get(w, UNK) for w in tokenize(t)] for t in texts]
    else:
        from transformers import BertTokenizerFast
        tok = BertTokenizerFast.from_pretrained(b['bert_name'])
        to_ids = lambda texts: [[b['piece2id'].get(p, UNK) for p in s] for s in tok(list(texts), add_special_tokens=False)['input_ids']]

    @torch.no_grad()
    def queue_probs(texts, bs=512):
        seqs = [torch.tensor(s or [UNK]) for s in to_ids(texts)]
        logits = torch.cat([net(pad_sequence(seqs[i:i + bs], batch_first=True, padding_value=PAD),
                                torch.tensor([len(s) for s in seqs[i:i + bs]])) for i in range(0, len(seqs), bs)])
        return F.softmax(logits, 1).numpy() @ b['Q']
    return b, queue_probs


def route(qp, cols, tau, phi_human=None, phi_route=None):
    """Same routing as the notebook: cut-off, out-of-scope -> HUMAN, fraud guard, fraud fast lane."""
    q7, p_oos = qp[:, :7], qp[:, 7]
    top, pred = q7.max(1), np.array(QUEUES, dtype=object)[q7.argmax(1)]
    out = np.where(top >= tau, pred, HUMAN).astype(object)
    out[p_oos >= top] = HUMAN
    pf = q7[:, QUEUES.index('FRAUD')]
    if phi_human is not None:
        out[(pred != 'FRAUD') & (pf >= phi_human)] = HUMAN
    if phi_route is not None:
        out[pf >= phi_route] = 'FRAUD'
    conf = np.array([qp[i, cols.index(o)] if o != HUMAN else top[i] for i, o in enumerate(out)])
    return out, conf


def predict(texts, bundle, queue_probs):
    texts = ['' if pd.isna(t) else str(t) for t in texts]
    out, conf = route(queue_probs(texts), bundle['cols'], **bundle['policy'])
    empty = np.array([len(re.findall(r'[a-z0-9]', t.lower())) == 0 for t in texts])
    out[empty], conf[empty] = HUMAN, 0.0                     # empty input always goes to a person
    return out, conf


def main():
    ap = argparse.ArgumentParser()
    default_model = ROOT / 'models' / 'final_model_v2.pt'
    if not default_model.exists():
        default_model = ROOT / 'models' / 'final_model.pt'
    ap.add_argument('--model', default=str(default_model))
    ap.add_argument('--data', help='CSV with id,text')
    ap.add_argument('--out', help='where to write id,queue,confidence')
    ap.add_argument('--text', help='one message; prints the JSON')
    a = ap.parse_args()
    bundle, qp_fn = load(a.model)
    print(f"model: {bundle['label']} | policy: {bundle['policy']}")
    if a.text is not None:
        o, c = predict([a.text], bundle, qp_fn)
        print(json.dumps({'queue': str(o[0]), 'confidence': round(float(c[0]), 2)}))
    if a.data:
        df = pd.read_csv(a.data, keep_default_na=False)
        o, c = predict(df.text.tolist(), bundle, qp_fn)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'id': df.id, 'queue': o, 'confidence': np.round(c, 4)}).to_csv(a.out, index=False)
        print(f'wrote {len(df)} predictions to {a.out}:', pd.Series(o).value_counts().to_dict())


if __name__ == '__main__':
    main()