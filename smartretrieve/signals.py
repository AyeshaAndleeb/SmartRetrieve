"""Uncertainty signals. Each one is oriented so that HIGHER means LESS certain."""

import numpy as np

from .metrics import normalize, token_f1

SIGNALS = ("token_prob", "entropy", "consistency")


def disagreement(draft, samples):
    """1 - mean token-F1 between the greedy draft and the sampled answers."""
    if not samples:
        raise ValueError("consistency needs at least one sample")
    if not normalize(draft):
        return 1.0
    return 1.0 - float(np.mean([token_f1(draft, s) for s in samples]))


def signal_matrix(rows):
    """Columns follow SIGNALS: 1 - geometric-mean token probability, mean entropy, disagreement."""
    return np.array(
        [
            [
                1.0 - np.exp(r["draft"]["mean_logprob"]),
                r["draft"]["mean_entropy"],
                disagreement(r["draft"]["answer"], r["samples"]["answers"]),
            ]
            for r in rows
        ],
        dtype=float,
    ).reshape(len(rows), len(SIGNALS))


class RankCombiner:
    """Average the train-set percentile ranks of the chosen signals. Uses no labels."""

    def __init__(self, names=SIGNALS):
        self.columns = [SIGNALS.index(n) for n in names]

    def fit(self, matrix):
        self.reference = np.sort(matrix[:, self.columns], axis=0)
        return self

    def score(self, matrix):
        ranks = []
        for j, column in enumerate(self.columns):
            reference = self.reference[:, j]
            low = np.searchsorted(reference, matrix[:, column], side="left")
            high = np.searchsorted(reference, matrix[:, column], side="right")
            ranks.append((low + high) / (2 * len(reference)))
        return np.mean(ranks, axis=0)
