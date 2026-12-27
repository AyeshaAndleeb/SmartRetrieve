"""Routing policies: the trained router, threshold tuning, and cost accounting."""

import re

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

WH_WORDS = ("who", "what", "which", "when", "where", "how", "why")


def surface_features(questions):
    rows = []
    for q in questions:
        toks = re.findall(r"\w+", q)
        lower = [t.lower() for t in toks]
        rows.append([
            len(toks),
            sum(t[0].isupper() for t in toks[1:]),
            float(any(c.isdigit() for c in q)),
            *[float(w in lower) for w in WH_WORDS],
        ])
    return np.array(rows, dtype=float)


def _questions(items):
    return [question for question, _ in items]


def _question_surface(items):
    return surface_features(_questions(items))


def _signal_values(items):
    return np.array([values for _, values in items], dtype=float)


def train_router(questions, labels, seed, signals=None):
    """Logistic regression predicting 'searching turns a wrong answer into a right one'.

    With `signals`, the uncertainty signals are added to the question features.
    """
    labels = np.asarray(labels, dtype=int)
    items = _items(questions, signals)
    smallest = min(labels.sum(), len(labels) - labels.sum())
    if smallest < 5:  # too few examples of one class to fit anything (tiny smoke runs)
        return DummyClassifier(strategy="prior").fit(np.zeros((len(items), 1)), labels)
    parts = [
        ("tfidf", Pipeline([
            ("pick", FunctionTransformer(_questions)),
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ])),
        ("surface", Pipeline([
            ("pick", FunctionTransformer(_question_surface)), ("scale", StandardScaler())])),
    ]
    if signals is not None:
        parts.append(("signals", Pipeline([
            ("pick", FunctionTransformer(_signal_values)), ("scale", StandardScaler())])))
    pipeline = Pipeline([("features", FeatureUnion(parts)),
                         ("model", LogisticRegression(max_iter=2000))])
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    search = GridSearchCV(pipeline, {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
                          scoring="neg_log_loss", cv=folds)
    return search.fit(items, labels)


def _items(questions, signals):
    if signals is None:
        return [(q, ()) for q in questions]
    return list(zip(questions, np.asarray(signals).tolist()))


def router_scores(router, questions, signals=None):
    items = _items(questions, signals)
    if isinstance(router, DummyClassifier):
        items = np.zeros((len(items), 1))
    probabilities = router.predict_proba(items)
    classes = list(router.classes_)
    return probabilities[:, classes.index(1)] if 1 in classes else np.zeros(len(items))


def candidate_thresholds(scores):
    unique = np.unique(scores)
    return np.concatenate([[-np.inf], (unique[:-1] + unique[1:]) / 2, [np.inf]])


def tune_threshold(scores, closed_correct, open_correct, search_price):
    """Maximise accuracy - search_price * search_rate. Ties go to fewer searches."""
    best = (-np.inf, np.inf)
    for t in candidate_thresholds(scores)[::-1]:  # high threshold = few searches first
        search = scores > t
        utility = np.where(search, open_correct, closed_correct).mean() - search_price * search.mean()
        if utility > best[0] + 1e-12:
            best = (utility, t)
    return float(best[1])


def threshold_for_rate(scores, rate):
    """Threshold whose search rate on `scores` is closest to `rate`."""
    candidates = candidate_thresholds(scores)
    gaps = [abs((scores > t).mean() - rate) for t in candidates]
    return float(candidates[int(np.argmin(gaps))])


def token_costs(rows, search, needs_draft, needs_samples):
    """Prompt + generated tokens per question.

    needs_draft: the policy reads the closed-book draft before deciding, so the draft is
    paid for even when it then searches. Otherwise only the answer actually used is paid for.
    """
    def total(part):
        return np.array([r[part]["prompt_tokens"] + r[part]["new_tokens"] for r in rows], float)

    search = np.asarray(search, bool)
    cost = np.where(search, total("open"), 0.0)
    cost += total("draft") if needs_draft else np.where(search, 0.0, total("draft"))
    if needs_samples:
        cost += total("samples")
    return cost


def latency_costs(rows, search, needs_draft, needs_samples, timing):
    """Seconds per question from measured batch-1 component means plus logged search time."""
    search = np.asarray(search, bool)
    lookup = np.array([r["retrieval_seconds"] for r in rows], float)
    cost = np.where(search, lookup + timing["open"], 0.0)
    cost += timing["draft"] if needs_draft else np.where(search, 0.0, timing["draft"])
    if needs_samples:
        cost += timing["samples"]
    return cost
