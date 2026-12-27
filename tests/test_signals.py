import numpy as np
import pytest

from smartretrieve.signals import RankCombiner, disagreement, signal_matrix


def test_disagreement():
    assert disagreement("Paris", ["Paris", "paris."]) == 0
    assert disagreement("Paris", ["Rome", "Oslo"]) == 1
    assert disagreement("Paris", ["Paris", "Rome"]) == 0.5
    assert disagreement("", ["", ""]) == 1  # an empty answer is never confident
    with pytest.raises(ValueError):
        disagreement("Paris", [])


def test_signals_rise_with_uncertainty():
    def row(logprob, entropy, samples):
        return {"draft": {"answer": "Paris", "mean_logprob": logprob, "mean_entropy": entropy},
                "samples": {"answers": samples}}
    sure, unsure = signal_matrix([row(-0.01, 0.05, ["Paris"]), row(-2.0, 3.0, ["Rome"])])
    assert (unsure > sure).all()


def test_rank_combiner_uses_only_train_reference_and_chosen_columns():
    train = np.arange(30, dtype=float).reshape(10, 3)
    combiner = RankCombiner(("entropy",)).fit(train)
    test = np.array([[99, -1, 99], [-1, 99, -1]], float)
    assert combiner.score(test).tolist() == [0.0, 1.0]
    # adding test rows must not change the score of the existing ones
    assert combiner.score(test[:1])[0] == 0.0
