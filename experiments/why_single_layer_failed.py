"""Find out why the single-layer LSTM and GRU called every hotel review neutral.

Repeats the notebook's setup (balanced training set, every review padded at the end to 1,861
tokens, class weights on top) and then changes one thing at a time.

python -m experiments.why_single_layer_failed LSTM notebook --reviews ... --glove ...
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import keras
import numpy as np
from keras import layers
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from sentiment.data import LABELS, load_glove, load_reviews
from sentiment.model import CELLS
from sentiment.text import build_vocabulary, encode, find_words

LENGTH = 1861
SETUPS = {
    "notebook": {"mask": False, "class_weights": True},
    "mask padding": {"mask": True, "class_weights": True},
    "drop class weights": {"mask": False, "class_weights": False},
    "both": {"mask": True, "class_weights": False},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", choices=CELLS)
    parser.add_argument("setup", choices=SETUPS)
    parser.add_argument("--reviews", required=True)
    parser.add_argument("--glove", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    setup = SETUPS[args.setup]
    keras.utils.set_random_seed(0)

    train, _, test = load_reviews("hotel", args.reviews)
    weights = compute_class_weight("balanced", classes=np.arange(3), y=train.labels)
    random = np.random.default_rng(42)
    size = np.bincount(train.labels).min()
    rows = np.concatenate(
        [random.choice(np.flatnonzero(train.labels == label), size, False) for label in range(3)]
    )
    random.shuffle(rows)
    reviews, labels = [train.reviews[i] for i in rows], train.labels[rows]
    vocabulary = build_vocabulary(reviews)

    def pad(texts):
        padded = np.zeros((len(texts), LENGTH), dtype="int32")
        for row, text in zip(padded, texts):
            numbers = encode(find_words(text), vocabulary)
            row[: len(numbers)] = numbers
        return padded

    glove = load_glove(args.glove, vocabulary)
    model = keras.Sequential(
        [
            layers.Embedding(
                *glove.shape,
                embeddings_initializer=keras.initializers.Constant(glove),
                mask_zero=setup["mask"],
                trainable=False,
            ),
            CELLS[args.cell](),
            layers.Dropout(0.5),
            layers.Dense(3, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", jit_compile=False)
    model.fit(
        pad(reviews),
        labels,
        epochs=args.epochs,
        batch_size=64,
        class_weight=dict(enumerate(weights)) if setup["class_weights"] else None,
        verbose=2,
    )
    guesses = model.predict(pad(test.reviews), batch_size=128, verbose=0).argmax(axis=1)
    counts = Counter(LABELS["hotel"][guess] for guess in guesses)
    result = {
        "cell": args.cell,
        "setup": args.setup,
        "epochs": args.epochs,
        "test_accuracy": accuracy_score(test.labels, guesses),
        "test_macro_f1": f1_score(test.labels, guesses, average="macro"),
        "predicted": counts,
    }
    print(result)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"failure-{args.cell}-{args.setup.replace(' ', '-')}.json"
    (args.out / name).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
