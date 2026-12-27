"""Answer scoring: SQuAD-style normalisation, exact match, token F1, containment."""

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans({c: " " for c in string.punctuation + "–—‘’“”"})


def normalize(text):
    """Lower-case, drop punctuation and articles, collapse whitespace."""
    text = text.lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def exact_match(prediction, golds):
    pred = normalize(prediction)
    return float(any(pred == normalize(g) for g in golds))


def contains_answer(prediction, golds):
    """1 if any gold alias appears in the prediction as whole words."""
    pred = f" {normalize(prediction)} "
    return float(any(n and f" {n} " in pred for n in map(normalize, golds)))


def token_f1(a, b):
    a, b = normalize(a).split(), normalize(b).split()
    if not a or not b:
        return float(a == b)
    common = sum((Counter(a) & Counter(b)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(a), common / len(b)
    return 2 * precision * recall / (precision + recall)


def best_f1(prediction, golds):
    return max((token_f1(prediction, g) for g in golds), default=0.0)


def score(prediction, golds):
    return {
        "accuracy": contains_answer(prediction, golds),
        "em": exact_match(prediction, golds),
        "f1": best_f1(prediction, golds),
    }
