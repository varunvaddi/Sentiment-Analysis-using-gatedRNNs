"""Score a review and measure how much each word mattered."""
from typing import NamedTuple

import numpy as np

from .batches import predict
from .text import UNKNOWN, Word, encode, find_words

TINY = 1e-30


class Decision(NamedTuple):
    scores: np.ndarray  # one probability per sentiment
    choice: int
    words: list[Word]
    weights: np.ndarray  # one signed share per word; the sizes add up to 1


def confidence_score(scores, choice):
    """Log odds of the choice, which still move when a probability is close to 0 or 1."""
    # Adding up the other scores is exact where 1 - chosen would round to zero.
    others = np.delete(scores, choice, axis=1).sum(axis=1)
    return np.log(scores[:, choice] + TINY) - np.log(others + TINY)


def decide(model, vocabulary, review):
    """Take out one word at a time and see how far the model's confidence moves.

    A positive weight means the word pushed the model toward its choice, and a negative weight
    means it pushed away. Returns None if the model knows no word in the review.
    """
    words = find_words(review)
    numbers = encode(words, vocabulary)
    if all(number == UNKNOWN for number in numbers):
        return None
    without_one = [numbers[:i] + numbers[i + 1 :] for i in range(len(numbers))]
    scores = predict(model, [numbers, *without_one], batch_size=64)
    choice = int(scores[0].argmax())
    confidence = confidence_score(scores, choice)
    effects = confidence[0] - confidence[1:]
    total = np.abs(effects).sum()
    return Decision(scores[0], choice, words, effects / total if total else effects)


def top_words(decision, count=8):
    """The words with the most weight, adding up repeats of the same word."""
    totals = {}
    for word, weight in zip(decision.words, decision.weights):
        totals[word.text] = totals.get(word.text, 0) + weight
    return sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)[:count]
