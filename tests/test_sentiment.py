import numpy as np
import pytest

from sentiment.explain import decide, top_words
from sentiment.model import CELLS, DESIGNS, build_model
from sentiment.render import highlight
from sentiment.text import MAX_WORDS, UNKNOWN, build_vocabulary, encode, find_words


def texts(review):
    return [word.text for word in find_words(review)]


@pytest.mark.parametrize("review", ["It wasn't good", "It was n't good", "It wasn’t good", "not good"])
def test_negation_is_kept(review):
    assert texts(review) == ["not", "good"]


def test_word_positions_point_into_the_original_review():
    review = "Great film!<br /><br />The hotel's POOL isn't open."
    assert [review[w.start : w.end] for w in find_words(review)] == [
        "Great", "film", "hotel's", "POOL", "isn't", "open",
    ]
    assert texts(review) == ["great", "film", "hotel", "pool", "not", "open"]


def test_long_reviews_are_cut():
    assert len(find_words("room " * 5000)) == MAX_WORDS


def test_vocabulary_numbers_common_words_first():
    vocabulary = build_vocabulary(["good good bad"], size=3)
    assert vocabulary == {"good": 2}
    assert encode(find_words("good bad"), vocabulary) == [2, UNKNOWN]


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.parametrize("cell", CELLS)
def test_padding_does_not_change_the_answer(cell, design):
    embeddings = np.random.default_rng(0).normal(size=(20, 8)).astype("float32")
    model = build_model(cell, design, embeddings, classes=3)
    short = np.array([[2, 5, 9, 4]])
    padded = np.pad(short, ((0, 0), (0, 60)))
    np.testing.assert_allclose(
        model.predict_on_batch(short), model.predict_on_batch(padded), atol=1e-5
    )


class WordCounter:
    """A stand-in model: 'good' (2) raises the positive score and 'bad' (3) lowers it."""

    def predict_on_batch(self, batch):
        margin = (batch == 2).sum(axis=1) - 2 * (batch == 3).sum(axis=1)
        positive = 1 / (1 + np.exp(-margin.astype(float)))
        return np.stack([1 - positive, positive], axis=1)


VOCABULARY = {"good": 2, "bad": 3, "room": 4}


def test_weights_are_signed_shares_of_the_decision():
    decision = decide(WordCounter(), VOCABULARY, "good room, bad good good good")
    assert decision.choice == 1
    np.testing.assert_allclose(decision.weights, [1 / 6, 0, -2 / 6, 1 / 6, 1 / 6, 1 / 6], atol=1e-6)
    words, weights = zip(*top_words(decision))
    assert words == ("good", "bad", "room")
    np.testing.assert_allclose(weights, [4 / 6, -2 / 6, 0], atol=1e-6)


@pytest.mark.parametrize("review", ["", "the and", "zzz qqq", "12345"])
def test_reviews_without_known_words_get_no_decision(review):
    assert decide(WordCounter(), VOCABULARY, review) is None


def test_one_word_review():
    decision = decide(WordCounter(), VOCABULARY, "bad")
    assert decision.choice == 0
    np.testing.assert_allclose(decision.weights, [1])


def test_highlight_escapes_the_review():
    review = "good <script>alert(1)</script> bad"
    html = highlight(review, decide(WordCounter(), VOCABULARY, review))
    assert "<script" not in html
    assert ">good</mark>" in html
