"""Train one model and write its weights and test scores.

python train.py hotel LSTM stacked --reviews tripadvisor_hotel_reviews.csv --glove glove.6B.100d.txt
"""
import argparse
import json
import time
from pathlib import Path

import keras
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

from sentiment.batches import TrainingBatches, predict
from sentiment.data import LABELS, load_glove, load_reviews
from sentiment.model import CELLS, DESIGNS, build_model
from sentiment.text import build_vocabulary, encode, find_words


def train(model, batches, valid_x, valid_y, max_epochs, patience):
    """Keep the epoch with the best validation macro F1."""
    best_score, best_weights, best_epoch = -1, None, 0
    for epoch in range(1, max_epochs + 1):
        for reviews, labels, weights in batches:
            model.train_on_batch(reviews, labels, sample_weight=weights)
        score = f1_score(valid_y, predict(model, valid_x).argmax(axis=1), average="macro")
        print(f"epoch {epoch}: validation macro F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score, best_weights, best_epoch = score, model.get_weights(), epoch
        elif epoch - best_epoch >= patience:
            break
    model.set_weights(best_weights)
    return best_score, best_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=LABELS)
    parser.add_argument("cell", choices=CELLS)
    parser.add_argument("design", choices=DESIGNS)
    parser.add_argument("--reviews", required=True)
    parser.add_argument("--glove", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()

    keras.utils.set_random_seed(args.seed)
    splits = load_reviews(args.dataset, args.reviews)
    vocabulary = build_vocabulary(splits[0].reviews)
    train_x, valid_x, test_x = (
        [encode(find_words(review), vocabulary) for review in split.reviews] for split in splits
    )
    train_y, valid_y, test_y = (split.labels for split in splits)
    # Fully balanced weights made the hotel models call too many reviews neutral. Their square root
    # scored higher on the validation reviews, in both accuracy and macro F1.
    weights = np.sqrt(compute_class_weight("balanced", classes=np.unique(train_y), y=train_y))

    names = LABELS[args.dataset]
    model = build_model(args.cell, args.design, load_glove(args.glove, vocabulary), len(names))
    # XLA was about twice as slow for these models on a CPU.
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", jit_compile=False)
    started = time.time()
    valid_f1, epoch = train(
        model,
        TrainingBatches(train_x, train_y, weights, args.seed),
        valid_x,
        valid_y,
        args.epochs,
        args.patience,
    )
    guesses = predict(model, test_x).argmax(axis=1)
    result = {
        "dataset": args.dataset,
        "cell": args.cell,
        "design": args.design,
        "seed": args.seed,
        "best_epoch": epoch,
        "seconds": round(time.time() - started),
        "validation_macro_f1": valid_f1,
        "test_accuracy": accuracy_score(test_y, guesses),
        "test_macro_f1": f1_score(test_y, guesses, average="macro"),
        "test_report": classification_report(
            test_y, guesses, target_names=names, output_dict=True, zero_division=0
        ),
        "test_confusion": confusion_matrix(test_y, guesses).tolist(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.dataset}-{args.cell}-{args.design}-{args.seed}"
    model.optimizer = None  # The app does not need it, and it triples the file size.
    model.save_weights(args.out / f"{name}.weights.h5")
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=1))
    (args.out / f"{args.dataset}-vocabulary.json").write_text(json.dumps(vocabulary))
    print(f"{name}: accuracy {result['test_accuracy']:.4f}, macro F1 {result['test_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
