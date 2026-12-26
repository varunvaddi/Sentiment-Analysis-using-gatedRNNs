"""Pad reviews of similar length together, so short ones are not padded to the longest."""
import numpy as np


def pad(sequences):
    # Rounding up to 50 keeps the number of different batch shapes small.
    longest = max(1, max(map(len, sequences)))
    padded = np.zeros((len(sequences), -(-longest // 50) * 50), dtype="int32")
    for row, sequence in zip(padded, sequences):
        row[: len(sequence)] = sequence
    return padded


class TrainingBatches:
    def __init__(self, sequences, labels, class_weights, seed, batch_size=64):
        self.sequences, self.labels, self.batch_size = sequences, labels, batch_size
        self.weights = class_weights[labels].astype("float32")
        self.random = np.random.default_rng(seed)
        self.lengths = np.array([len(s) for s in sequences])

    def __iter__(self):
        """Shuffle, then sort by length only inside large chunks so batches still vary."""
        order = self.random.permutation(len(self.sequences))
        chunk = self.batch_size * 50
        batches = []
        for start in range(0, len(order), chunk):
            rows = order[start : start + chunk]
            rows = rows[np.argsort(self.lengths[rows], kind="stable")]
            batches += [rows[i : i + self.batch_size] for i in range(0, len(rows), self.batch_size)]
        self.random.shuffle(batches)
        for rows in batches:
            yield pad([self.sequences[i] for i in rows]), self.labels[rows], self.weights[rows]


def predict(model, sequences, batch_size=256):
    """Class probabilities for each sequence, in the order given."""
    order = np.argsort([len(s) for s in sequences], kind="stable")
    parts = []
    for start in range(0, len(order), batch_size):
        batch = pad([sequences[i] for i in order[start : start + batch_size]])
        parts.append(model.predict_on_batch(batch))
    scores = np.concatenate(parts)
    return scores[np.argsort(order)]
