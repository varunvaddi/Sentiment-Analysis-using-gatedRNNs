"""Turn review text into the word numbers the models read."""
import re
from collections import Counter
from typing import NamedTuple

PAD, UNKNOWN = 0, 1
MAX_WORDS = 300

# NLTK's English stop words, except the negations: dropping "not" turns "not good" into "good".
STOP_WORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being
below between both but by can d did do does doing down during each few for from further had
has have having he her here hers herself him himself his how i if in into is it its itself
just ll m me more most my myself now o of off on once only or other our ours ourselves out
over own re s same she should so some such t than that the their theirs them themselves then
there these they this those through to too under until up ve very was we were what when
where which while who whom why will with y you your yours yourself yourselves
""".split())

# The hotel reviews split "didn't" into "did n't", so n't can also stand alone.
WORD = re.compile(r"n['’]t\b|[a-z]+(?:['’][a-z]+)*", re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]{1,50}>")


class Word(NamedTuple):
    text: str
    start: int
    end: int


def find_words(review):
    """The words the models use, with their positions in the original review."""
    # Blank out tags with spaces so the positions still match.
    review = HTML_TAG.sub(lambda tag: " " * len(tag.group()), review)
    words = []
    for match in WORD.finditer(review):
        text = match.group().lower().replace("’", "'")
        if text.endswith("n't"):
            text = "not"
        else:
            text = text.split("'")[0]
        if text not in STOP_WORDS:
            words.append(Word(text, match.start(), match.end()))
    return words[:MAX_WORDS]


def build_vocabulary(reviews, size=10_000):
    """Number the most common words, leaving 0 for padding and 1 for unknown words."""
    counts = Counter(word.text for review in reviews for word in find_words(review))
    return {word: number for number, (word, _) in enumerate(counts.most_common(size - 2), start=2)}


def encode(words, vocabulary):
    return [vocabulary.get(word.text, UNKNOWN) for word in words]
