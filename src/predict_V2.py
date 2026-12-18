"""Use the saved final model to route messages without retraining.

Examples:
  python src/predict.py --text "My ATM Card is not working"
  python src/predict.py --data data/frozen_test.csv --out results/final/neural.csv

Input CSV columns: id,text
Output CSV columns: id,queue,confidence
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence


ROOT = Path(__file__).resolve().parent.parent
QUEUES = ['FRAUD', 'CARDS', 'CHARGES', 'TRANSFERS', 'TOPUPS', 'ACCOUNT', 'CASH']
HUMAN = 'HUMAN'
PAD = 0
UNK = 1


# These model classes must match the layers used to create the saved checkpoint.
class Baseline2(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hidden=128, n_out=78):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_out)

    def forward(self, token_ids, lengths):
        embeddings = self.emb(token_ids)
        packed = pack_padded_sequence(
            embeddings, lengths, batch_first=True, enforce_sorted=False
        )
        _, (hidden_state, _) = self.lstm(packed)
        return self.out(hidden_state[-1])


class EmbLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden=128, dense=(256, 128),
                 dropout=0.5, emb_dropout=0.25, n_out=78):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.emb_drop = nn.Dropout(emb_dropout)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dense = nn.Sequential(
            nn.Linear(4 * hidden, dense[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense[0], dense[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(dense[1], n_out)

    def forward(self, token_ids, lengths):
        embeddings = self.emb_drop(self.emb(token_ids))
        packed = pack_padded_sequence(
            embeddings, lengths, batch_first=True, enforce_sorted=False
        )
        packed_output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=token_ids.size(1)
        )

        # Ignore padding when calculating each message's mean and maximum.
        mask = (token_ids != PAD).unsqueeze(-1)
        mean = (output * mask).sum(1) / lengths.unsqueeze(1).float()
        maximum = output.masked_fill(~mask, -1e4).max(1).values
        combined = torch.cat([maximum, mean], dim=1)
        return self.out(self.dense(combined))


def tokenize(text):
    """Split a message into lowercase words and numbers."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def load_model(model_path):
    """Load the saved model and return its bundle and probability function."""
    bundle = torch.load(model_path, weights_only=False)

    if bundle['kind'] == 'tfidf_lr':
        from nltk.stem import PorterStemmer
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        stemmer = PorterStemmer()

        def prepare_text(text):
            if not bundle['cleaned']:
                return text
            words = re.findall(r'[a-z]+', text.lower())
            useful_words = [word for word in words if word not in ENGLISH_STOP_WORDS]
            return ' '.join(stemmer.stem(word) for word in useful_words)

        def get_queue_probabilities(texts):
            prepared_texts = [prepare_text(text) for text in texts]
            features = bundle['vec'].transform(prepared_texts)
            class_probabilities = bundle['clf'].predict_proba(features)
            return class_probabilities @ bundle['Q']

        return bundle, get_queue_probabilities

    vocab_size = bundle['init']['vocab_size']
    embedding_size = bundle['init']['emb_dim']
    if bundle['kind'] == 'Baseline2':
        model = Baseline2(vocab_size, embedding_size)
    else:
        model = EmbLSTM(vocab_size, embedding_size)

    model.load_state_dict(bundle['state_dict'])
    model.eval()

    if bundle['word2id'] is not None:
        def texts_to_ids(texts):
            sequences = []
            for text in texts:
                words = tokenize(text)
                sequences.append([bundle['word2id'].get(word, UNK) for word in words])
            return sequences
    else:
        from transformers import BertTokenizerFast

        tokenizer = BertTokenizerFast.from_pretrained(bundle['bert_name'])

        def texts_to_ids(texts):
            encoded = tokenizer(list(texts), add_special_tokens=False)['input_ids']
            sequences = []
            for pieces in encoded:
                sequences.append([bundle['piece2id'].get(piece, UNK) for piece in pieces])
            return sequences

    @torch.no_grad()
    def get_queue_probabilities(texts, batch_size=512):
        sequences = []
        for ids in texts_to_ids(texts):
            # An unknown token gives an empty message a valid sequence length.
            sequences.append(torch.tensor(ids or [UNK]))

        batch_logits = []
        for start in range(0, len(sequences), batch_size):
            batch_sequences = sequences[start:start + batch_size]
            lengths = torch.tensor([len(sequence) for sequence in batch_sequences])
            padded = pad_sequence(batch_sequences, batch_first=True, padding_value=PAD)
            batch_logits.append(model(padded, lengths))

        logits = torch.cat(batch_logits)
        class_probabilities = F.softmax(logits, dim=1).numpy()
        return class_probabilities @ bundle['Q']

    return bundle, get_queue_probabilities


def route_messages(queue_probabilities, columns, policy):
    """Apply the saved confidence and fraud rules to model probabilities."""
    queue_probabilities_only = queue_probabilities[:, :len(QUEUES)]
    out_of_scope_probabilities = queue_probabilities[:, len(QUEUES)]

    top_probabilities = queue_probabilities_only.max(axis=1)
    best_queue_indexes = queue_probabilities_only.argmax(axis=1)
    best_queues = np.array(QUEUES, dtype=object)[best_queue_indexes]

    # Send low-confidence or out-of-scope messages to a person.
    predictions = np.where(
        top_probabilities >= policy['tau'], best_queues, HUMAN
    ).astype(object)
    predictions[out_of_scope_probabilities >= top_probabilities] = HUMAN

    fraud_probabilities = queue_probabilities_only[:, QUEUES.index('FRAUD')]
    if policy.get('phi_human') is not None:
        fraud_needs_review = (
            (best_queues != 'FRAUD')
            & (fraud_probabilities >= policy['phi_human'])
        )
        predictions[fraud_needs_review] = HUMAN

    if policy.get('phi_route') is not None:
        fraud_fast_lane = fraud_probabilities >= policy['phi_route']
        predictions[fraud_fast_lane] = 'FRAUD'

    # For routed messages, confidence is the probability of the selected queue.
    # For HUMAN, use the highest in-scope queue probability, as in the original.
    confidence = []
    for row_index, queue in enumerate(predictions):
        if queue == HUMAN:
            confidence.append(top_probabilities[row_index])
        else:
            confidence.append(queue_probabilities[row_index, columns.index(queue)])

    return predictions, np.array(confidence)


def predict_messages(texts, bundle, get_queue_probabilities):
    """Predict a queue and confidence for every input message."""
    cleaned_texts = []
    for text in texts:
        cleaned_texts.append('' if pd.isna(text) else str(text))

    queue_probabilities = get_queue_probabilities(cleaned_texts)
    predictions, confidence = route_messages(
        queue_probabilities, bundle['cols'], bundle['policy']
    )

    # Messages with no letters or numbers always go to a person.
    empty_messages = np.array([
        re.search(r'[a-z0-9]', text.lower()) is None for text in cleaned_texts
    ])
    predictions[empty_messages] = HUMAN
    confidence[empty_messages] = 0.0
    return predictions, confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=str(ROOT / 'models' / 'final_model.pt'))
    parser.add_argument('--data', help='CSV file with id and text columns')
    parser.add_argument('--out', help='Output CSV path')
    parser.add_argument('--text', help='One message to predict')
    args = parser.parse_args()

    bundle, get_queue_probabilities = load_model(args.model)
    print(f"model: {bundle['label']} | policy: {bundle['policy']}")

    if args.text is not None:
        predictions, confidence = predict_messages(
            [args.text], bundle, get_queue_probabilities
        )
        result = {
            'queue': str(predictions[0]),
            'confidence': round(float(confidence[0]), 2),
        }
        print(json.dumps(result))

    if args.data:
        if not args.out:
            parser.error('--out is required when --data is provided')

        data = pd.read_csv(args.data, keep_default_na=False)
        predictions, confidence = predict_messages(
            data['text'].tolist(), bundle, get_queue_probabilities
        )

        output_path = Path(args.out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results = pd.DataFrame({
            'id': data['id'],
            'queue': predictions,
            'confidence': np.round(confidence, 4),
        })
        results.to_csv(output_path, index=False)
        counts = pd.Series(predictions).value_counts().to_dict()
        print(f'wrote {len(data)} predictions to {output_path}:', counts)


if __name__ == '__main__':
    main()
