"""Load the two review datasets and the GloVe vectors."""
import gzip
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = {"hotel": ["negative", "neutral", "positive"], "movie": ["negative", "positive"]}


class Split(NamedTuple):
    reviews: list
    labels: np.ndarray


def load_reviews(dataset, path):
    """Read a dataset and split it 80/10/10 with the notebooks' random state."""
    table = pd.read_csv(path)
    if dataset == "hotel":
        reviews = table["Review"]
        labels = pd.cut(table["Rating"], [0, 2, 3, 5], labels=False)
    else:
        table = table.drop_duplicates("review")
        reviews = table["review"]
        labels = table["sentiment"].replace({"negative": 0, "positive": 1}).astype(int)
    train_x, rest_x, train_y, rest_y = train_test_split(
        reviews, labels, test_size=0.2, stratify=labels, random_state=42
    )
    valid_x, test_x, valid_y, test_y = train_test_split(
        rest_x, rest_y, test_size=0.5, stratify=rest_y, random_state=42
    )
    return [
        Split(x.tolist(), y.to_numpy())
        for x, y in ((train_x, train_y), (valid_x, valid_y), (test_x, test_y))
    ]


def load_glove(path, vocabulary, size=100):
    """GloVe vectors for the vocabulary. Words GloVe lacks stay at zero."""
    vectors = np.zeros((len(vocabulary) + 2, size), dtype="float32")
    open_file = gzip.open if str(path).endswith(".gz") else open
    with open_file(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            word, *values = line.rstrip().split(" ")
            if word in vocabulary and len(values) == size:
                vectors[vocabulary[word]] = np.array(values, dtype="float32")
    return vectors
