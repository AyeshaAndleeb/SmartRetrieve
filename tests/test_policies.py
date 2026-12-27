import numpy as np

from smartretrieve.policies import (latency_costs, router_scores, surface_features, threshold_for_rate,
                                    token_costs, train_router, tune_threshold)

ROWS = [{"draft": {"prompt_tokens": 10, "new_tokens": 2}, "samples": {"prompt_tokens": 10, "new_tokens": 15},
         "open": {"prompt_tokens": 100, "new_tokens": 3}, "retrieval_seconds": 0.5}] * 2


def test_threshold_separates_useful_searches():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    closed, opened = np.array([1, 1, 0, 0]), np.array([1, 1, 1, 1])
    t = tune_threshold(scores, closed, opened, 0.1)
    assert (scores > t).tolist() == [False, False, True, True]


def test_threshold_extremes():
    scores = np.array([0.1, 0.5, 0.9])
    zeros, ones = np.zeros(3), np.ones(3)
    assert tune_threshold(scores, ones, ones, 0.0) == np.inf    # tie: prefer no search
    assert tune_threshold(scores, zeros, ones, 0.1) == -np.inf  # search always pays
    assert tune_threshold(scores, zeros, ones, 1.5) == np.inf   # search is too expensive


def test_threshold_for_rate():
    scores = np.linspace(0, 1, 100)
    assert abs((scores > threshold_for_rate(scores, 0.25)).mean() - 0.25) < 0.011


def test_token_accounting():
    search = [True, False]
    assert token_costs(ROWS, search, False, False).tolist() == [103, 12]
    assert token_costs(ROWS, search, True, False).tolist() == [115, 12]
    assert token_costs(ROWS, search, True, True).tolist() == [140, 37]


def test_latency_accounting():
    timing = {"draft": 1.0, "samples": 2.0, "open": 3.0}
    assert latency_costs(ROWS, [True, False], False, False, timing).tolist() == [3.5, 1.0]
    assert latency_costs(ROWS, [True, False], True, True, timing).tolist() == [6.5, 3.0]


def test_router_learns_and_is_deterministic():
    questions = [f"Who directed film number {i}?" if i % 2 else f"what colour is thing {i}" for i in range(80)]
    labels = [i % 2 for i in range(80)]
    a = router_scores(train_router(questions, labels, 0), questions)
    b = router_scores(train_router(questions, labels, 0), questions)
    assert (a == b).all()
    assert a[1::2].min() > a[::2].max()


def test_router_can_use_signals():
    questions, labels = ["same question"] * 80, np.arange(80) % 2
    signals = np.column_stack([labels, np.zeros(80), np.zeros(80)]).astype(float)
    scores = router_scores(train_router(questions, labels, 0, signals), questions, signals)
    assert scores[labels == 1].min() > scores[labels == 0].max()


def test_router_survives_single_class():
    assert router_scores(train_router(["a", "b"], [0, 0], 0), ["c"]).tolist() == [0]


def test_surface_features_handle_empty_text():
    assert surface_features(["", "Who was Bob in 1999?"]).shape == (2, 10)
