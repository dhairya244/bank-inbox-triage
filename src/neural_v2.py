"""Neural v2: 5-seed Word2Vec + BiLSTM ensemble, blended with a word + character TF-IDF model.

Why: one seed moves cost by Rs 300-1,100, the shipped model missed 3 frauds on the frozen test,
and it falls apart on new wording (field A). Averaging seeds cuts the noise; character n-grams
cope with words the BiLSTM has never seen. Everything is chosen on validation only.

    python src/neural_v2.py        ->  models/final_model_v2.pt and results for val, field A, field B
"""
import copy, importlib.util, json, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader
from gensim.models import Word2Vec
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 7, 123, 2024, 99]           # 42 is the shipped v1 model's seed
BLEND_WEIGHTS = [1.0, 0.8, 0.7, 0.6, 0.5]  # share of the neural ensemble; the rest is TF-IDF

# client's scorer gives the queues, costs and limits
spec = importlib.util.spec_from_file_location('accept', ROOT / 'client' / 'accept.py')
accept = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accept)
QUEUES, HUMAN, OOS = accept.QUEUES, accept.HUMAN, accept.OOS
COLS = QUEUES + [OOS]
FRAUD_I = QUEUES.index('FRAUD')


# 1. Data: train + 100 out-of-scope messages as a 78th class, same as the notebook
train = pd.read_csv(ROOT / 'data' / 'splits' / 'train.csv', keep_default_na=False)
oos = pd.read_csv(ROOT / 'data' / 'oos_train.csv', keep_default_na=False)
oos = oos.assign(id=[f'OT{i:03d}' for i in range(len(oos))], intent='out_of_scope', queue=OOS)
train = pd.concat([train, oos[train.columns]], ignore_index=True)
SETS = {name: pd.read_csv(ROOT / path, keep_default_na=False) for name, path in
        [('val', 'data/splits/val.csv'), ('field_a', 'data/field_a.csv'), ('field_b', 'data/field_b.csv')]}

intent2queue = pd.read_csv(ROOT / 'client' / 'intent_to_queue.csv').set_index('intent')['queue'].to_dict()
intent2queue['out_of_scope'] = OOS
CLASSES = sorted(train.intent.unique())
C2I = {c: i for i, c in enumerate(CLASSES)}
Q = np.zeros((len(CLASSES), len(COLS)))
for i, c in enumerate(CLASSES):
    Q[i, COLS.index(intent2queue[c])] = 1

y_tr = train.intent.map(C2I).values
y_va = SETS['val'].intent.map(C2I).values
GOLD_VAL = SETS['val'].queue.values


# 2. Words -> ids (same tokeniser as the notebook and predict.py)
def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


PAD, UNK = 0, 1
TOKS = [tokenize(t) for t in train.text]
W2I = {w: i + 2 for i, w in enumerate(sorted({w for toks in TOKS for w in toks}))}
VOCAB = len(W2I) + 2


def encode(texts):
    return [torch.tensor([W2I.get(w, UNK) for w in tokenize(t)] or [UNK]) for t in texts]


X_TR = encode(train.text)
X = {s: encode(d.text) for s, d in SETS.items()}


# 3. The shipped model's network, unchanged
class EmbLSTM(nn.Module):
    def __init__(self, emb_matrix, hidden=128, dense=(256, 128), dropout=0.5, emb_dropout=0.25, n_out=len(CLASSES)):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_matrix), freeze=False, padding_idx=PAD)
        self.emb_drop = nn.Dropout(emb_dropout)
        self.lstm = nn.LSTM(emb_matrix.shape[1], hidden, batch_first=True, bidirectional=True)
        self.dense = nn.Sequential(nn.Linear(4 * hidden, dense[0]), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(dense[0], dense[1]), nn.ReLU(), nn.Dropout(dropout))
        self.out = nn.Linear(dense[1], n_out)
        for name, p in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)
                if 'bias_ih' in name:
                    p.data[hidden:2 * hidden] = 1.0     # forget gate starts open
        for m in list(self.dense) + [self.out]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, lengths):
        e = self.emb_drop(self.emb(x))
        out, _ = self.lstm(pack_padded_sequence(e, lengths, batch_first=True, enforce_sorted=False))
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != PAD).unsqueeze(-1)
        mean_pool = (out * mask).sum(1) / lengths.unsqueeze(1).float()
        max_pool = out.masked_fill(~mask, -1e4).max(1).values
        return self.out(self.dense(torch.cat([max_pool, mean_pool], 1)))


@torch.no_grad()
def logits_of(model, seqs, bs=512):
    model.eval()
    return torch.cat([model(pad_sequence(seqs[i:i + bs], batch_first=True, padding_value=PAD),
                            torch.tensor([len(s) for s in seqs[i:i + bs]])) for i in range(0, len(seqs), bs)])


def collate(batch):
    seqs, ys = zip(*batch)
    return pad_sequence(seqs, batch_first=True, padding_value=PAD), torch.tensor([len(s) for s in seqs]), torch.tensor(ys)


def train_one(seed):
    """Word2Vec + BiLSTM with the v1 stopping rule: Adam 2e-3, batch 64, patience 5, max 40."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    w2v = Word2Vec(sentences=TOKS, vector_size=100, window=5, min_count=1, sg=1, epochs=40, seed=seed, workers=1)
    M = np.zeros((VOCAB, 100), dtype=np.float32)
    for w, i in W2I.items():
        M[i] = w2v.wv[w]
    M[UNK] = M[2:].mean(0)

    torch.manual_seed(seed)
    model = EmbLSTM(M)
    loader = DataLoader(list(zip(X_TR, y_tr.tolist())), batch_size=64, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    ytr, yva = torch.tensor(y_tr), torch.tensor(y_va)
    rows, best, bad, best_state = [], np.inf, 0, None
    for epoch in range(1, 41):
        model.train()
        for x, lengths, y in loader:
            opt.zero_grad()
            F.cross_entropy(model(x, lengths), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        lt, lv = logits_of(model, X_TR), logits_of(model, X['val'])
        rows.append(dict(seed=seed, epoch=epoch, train_loss=round(F.cross_entropy(lt, ytr).item(), 4),
                         val_loss=round(F.cross_entropy(lv, yva).item(), 4),
                         val_acc=round((lv.argmax(1) == yva).float().mean().item(), 4)))
        if rows[-1]['val_loss'] < best:
            best, bad, best_state = rows[-1]['val_loss'], 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= 5:
            break
    model.load_state_dict(best_state)
    print(f'seed {seed}: stopped at epoch {epoch}, best val loss {best:.4f}')
    return model, rows


# 4. Same routing and policy search as the notebook
def route(qp, tau, phi_human=None, phi_route=None):
    q7, p_oos = qp[:, :7], qp[:, 7]
    top, pred = q7.max(1), np.array(QUEUES, dtype=object)[q7.argmax(1)]
    out = np.where(top >= tau, pred, HUMAN).astype(object)
    out[p_oos >= top] = HUMAN
    pf = q7[:, FRAUD_I]
    if phi_human is not None:
        out[(pred != 'FRAUD') & (pf >= phi_human)] = HUMAN
    if phi_route is not None:
        out[pf >= phi_route] = 'FRAUD'
    conf = np.array([qp[i, COLS.index(o)] if o != HUMAN else top[i] for i, o in enumerate(out)])
    return out, conf


def score(gold, out):
    ids = [str(i) for i in range(len(gold))]
    m = accept.metrics(dict(zip(ids, gold)), dict(zip(ids, out)))
    m['failed'] = sum(ok is False for *_, ok in accept.verdicts(m))
    return m


TAUS = [0.0] + [round(float(t), 3) for t in np.arange(0.20, 0.96, 0.025)] + [0.97, 0.99]
PHI_H = [None, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
PHI_R = [None, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]


def search_policy(qp):
    best_key, best = None, None
    for tau in TAUS:
        for ph in PHI_H:
            for pr in PHI_R:
                if ph is not None and pr is not None and ph >= pr:
                    continue
                m = score(GOLD_VAL, route(qp, tau, ph, pr)[0])
                key = (m['failed'], round(m['cost'], 6), -m['auto'])
                if best_key is None or key < best_key:
                    best_key, best = key, dict(tau=tau, phi_human=ph, phi_route=pr)
    return best


def main():
    t0 = time.time()

    # 5. Five seeds of the shipped model
    members, loss_rows, probs = [], [], []
    for seed in SEEDS:
        model, rows = train_one(seed)
        members.append(model)
        loss_rows += rows
        probs.append({s: F.softmax(logits_of(model, X[s]), 1).numpy() for s in X})
    pd.DataFrame(loss_rows).to_csv(ROOT / 'results' / 'neural_v2_loss.csv', index=False)

    # 6. Word + character TF-IDF with logistic regression (DEC-003's best alternative), 78 classes
    word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    char_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    feats = lambda texts: hstack([word_vec.transform(texts), char_vec.transform(texts)]).tocsr()
    word_vec.fit(train.text)
    char_vec.fit(train.text)
    lr = LogisticRegression(max_iter=3000, C=10.0, random_state=42)
    lr.fit(feats(train.text), y_tr)
    lr_probs = {s: lr.predict_proba(feats(d.text)) for s, d in SETS.items()}

    # 7. Candidates, each with its own operating point found on validation
    ens = {s: np.mean([p[s] for p in probs], 0) for s in X}
    cands = {'v1 setup, seed 42 only': {s: probs[0][s] for s in X}, 'tfidf word+char only': lr_probs}
    weight = {'v1 setup, seed 42 only': 1.0, 'tfidf word+char only': 0.0}
    for w in BLEND_WEIGHTS:
        name = '5-seed ensemble' if w == 1.0 else f'5-seed ensemble {w:.0%} + tfidf {1 - w:.0%}'
        cands[name] = {s: w * ens[s] + (1 - w) * lr_probs[s] for s in X}
        weight[name] = w

    table = []
    for name, p in cands.items():
        qp = {s: p[s] @ Q for s in p}
        policy = search_policy(qp['val'])
        m = score(GOLD_VAL, route(qp['val'], **policy)[0])
        table.append(dict(candidate=name, **policy, failed=m['failed'], cost=round(m['cost'], 2),
                          auto=m['auto'], mis=m['mis'], fraud_missed=m['fraud_missed'], oos_auto=m['oos_auto'],
                          intent_acc=round((p['val'].argmax(1) == y_va).mean(), 4)))
        cands[name] = (qp, policy)
    table = pd.DataFrame(table).sort_values(['failed', 'cost', 'auto'], ascending=[True, True, False])
    table.to_csv(ROOT / 'results' / 'val' / 'neural_v2_candidates.csv', index=False)
    print(table.to_string(index=False))

    # 8. The cheapest candidate that passes every term on validation ships
    best_name = table.iloc[0].candidate
    qp, policy = cands[best_name]
    w = weight[best_name]
    keep = [] if w == 0 else (members[:1] if best_name.startswith('v1') else members)
    print(f'chosen on validation: {best_name} | policy {policy}')

    for split, folder, name in [('val', 'val', 'neural_v2'), ('field_a', 'field', 'a_neural_v2'), ('field_b', 'field', 'b_neural_v2')]:
        out, conf = route(qp[split], **policy)
        pd.DataFrame({'id': SETS[split].id, 'queue': out, 'confidence': np.round(conf, 4)}) \
            .to_csv(ROOT / 'results' / folder / f'{name}.csv', index=False)

    bundle = dict(kind='ensemble', name='neural_v2', label=best_name, policy=policy, classes=CLASSES, Q=Q, cols=COLS,
                  word2id=W2I, members=[dict(state_dict=m.state_dict(), init=dict(vocab_size=VOCAB, emb_dim=100))
                                        for m in keep],
                  neural_weight=w, word_vec=word_vec, char_vec=char_vec, lr=lr)
    torch.save(bundle, ROOT / 'models' / 'final_model_v2.pt')
    (ROOT / 'results' / 'val' / 'neural_v2_policy.json').write_text(
        json.dumps(dict(model=best_name, neural_weight=w, policy=policy, chosen_on='data/splits/val.csv'), indent=2))
    print(f'saved models/final_model_v2.pt in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
