"""Replay every policy on the logged generations and compute the reported numbers.

Closed-book and with-search answers are generated for every question, so a policy's
answer is known exactly for either decision. Fitting uses train, thresholds use
validation, and test is only scored.
"""

import random

import numpy as np
from scipy.stats import rankdata

from .metrics import score
from .policies import (latency_costs, router_scores, threshold_for_rate, token_costs, train_router,
                       tune_threshold)
from .signals import SIGNALS, RankCombiner, signal_matrix

METRICS = ("accuracy", "em", "f1")
NAMES = {
    "never": "Never search",
    "always": "Always search",
    "token_prob": "Unsure: token probability",
    "entropy": "Unsure: entropy",
    "consistency": "Unsure: answer consistency",
    "combined": "Unsure: all three signals",
    "router_question": "Classifier: question only",
    "router_full": "Classifier: question + signals",
}
ABLATIONS = {
    "token_prob": ("token_prob",),
    "entropy": ("entropy",),
    "consistency": ("consistency",),
    "no_token_prob": ("entropy", "consistency"),
    "no_entropy": ("token_prob", "consistency"),
    "no_consistency": ("token_prob", "entropy"),
    "combined": SIGNALS,
}


def outcomes(rows):
    """{'closed'|'open': {metric: array}} for a list of generation rows."""
    result = {}
    for name, part in (("closed", "draft"), ("open", "open")):
        scored = [score(r[part]["answer"], r["answers"]) for r in rows]
        result[name] = {m: np.array([s[m] for s in scored]) for m in METRICS}
    return result


def bootstrap_indices(datasets, n_boot, seed):
    """Question-level resamples, stratified by dataset, shared by all policies (paired)."""
    rng = np.random.default_rng(seed)
    datasets = np.asarray(datasets)
    blocks = []
    for name in sorted(set(datasets)):
        where = np.flatnonzero(datasets == name)
        blocks.append(where[rng.integers(0, len(where), (n_boot, len(where)))])
    return np.concatenate(blocks, axis=1)


def mean_ci(values, indices):
    values = np.asarray(values, float)
    low, high = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}


def auroc(scores, labels):
    labels = np.asarray(labels, bool)
    positive, negative = labels.sum(), (~labels).sum()
    if not positive or not negative:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - positive * (positive + 1) / 2) / (positive * negative))


def auroc_ci(scores, labels, indices):
    scores, labels = np.asarray(scores), np.asarray(labels, bool)
    draws = np.array([auroc(scores[i], labels[i]) for i in indices])
    draws = draws[~np.isnan(draws)]
    if not len(draws):
        return {"mean": None, "low": None, "high": None}
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"mean": auroc(scores, labels), "low": float(low), "high": float(high)}


def helped(out):
    """1 where searching turns a wrong answer into a right one."""
    return (out["open"]["accuracy"] > out["closed"]["accuracy"]).astype(int)


def policy_scores(rows, seed):
    """Fit on train and return {policy: {split: score}}; a higher score means search."""
    matrices = {s: signal_matrix(rows[s]) for s in rows}
    questions = {s: [r["question"] for r in rows[s]] for s in rows}
    scores = {}
    for name, used in ABLATIONS.items():
        if len(used) == 1:
            column = SIGNALS.index(used[0])
            scores[name] = {s: matrices[s][:, column] for s in rows}
        else:
            combiner = RankCombiner(used).fit(matrices["train"])
            scores[name] = {s: combiner.score(matrices[s]) for s in rows}
    labels = helped(outcomes(rows["train"]))
    for name, use_signals in (("router_question", False), ("router_full", True)):
        router = train_router(questions["train"], labels, seed,
                              matrices["train"] if use_signals else None)
        scores[name] = {
            s: router_scores(router, questions[s], matrices[s] if use_signals else None)
            for s in rows}
    return scores


def needs(name):
    """(needs_draft, needs_samples): what a policy must pay for before deciding."""
    if name in ("never", "always", "router_question"):
        return False, False
    if name == "router_full":
        return True, True
    return True, "consistency" in ABLATIONS[name]


def summarise(rows, out, search, name, timing, indices, baselines):
    """Every reported number for one policy's decisions on one set of questions."""
    search = np.asarray(search, bool)
    chosen = {m: np.where(search, out["open"][m], out["closed"][m]) for m in METRICS}
    result = {m: mean_ci(chosen[m], indices) for m in METRICS}
    result["search_rate"] = mean_ci(search, indices)
    result["searches"] = int(search.sum())
    result["tokens"] = mean_ci(token_costs(rows, search, *needs(name)), indices)
    if timing:
        result["latency_s"] = mean_ci(latency_costs(rows, search, *needs(name), timing), indices)
    for other in baselines:
        reference = out["open" if other == "always" else "closed"]["accuracy"]
        result[f"accuracy_minus_{other}"] = mean_ci(chosen["accuracy"] - reference, indices)
    result["accuracy_minus_random"] = random_gap(chosen["accuracy"], search, out, indices)
    return result


def random_gap(correct, search, out, indices):
    """Accuracy minus the expected accuracy of searching at random at the same rate."""
    def gap(i):
        rate = search[i].mean(axis=-1)
        closed = out["closed"]["accuracy"][i].mean(axis=-1)
        opened = out["open"]["accuracy"][i].mean(axis=-1)
        return correct[i].mean(axis=-1) - ((1 - rate) * closed + rate * opened)

    low, high = np.percentile(gap(indices), [2.5, 97.5])
    return {"mean": float(gap(np.arange(len(correct)))), "low": float(low), "high": float(high)}


def curve(scores, out, points=101):
    """Test accuracy at every search rate, searching the highest-scoring questions first."""
    order = np.argsort(-scores, kind="stable")
    gain = (out["open"]["accuracy"] - out["closed"]["accuracy"])[order]
    accuracy = out["closed"]["accuracy"].mean() + np.concatenate([[0], np.cumsum(gain)]) / len(gain)
    k = np.linspace(0, len(gain), points).round().astype(int)
    return {"search_rate": (k / len(gain)).tolist(), "accuracy": accuracy[k].tolist()}


def failures(rows, out, search, seed, per_type=4):
    """Randomly drawn (not hand-picked) examples of each way routing can go wrong."""
    closed, opened = out["closed"]["accuracy"] > 0, out["open"]["accuracy"] > 0
    types = {
        "missed_search": ~search & ~closed & opened,
        "harmful_search": search & closed & ~opened,
        "needless_search": search & closed & opened,
        "search_did_not_help": search & ~closed & ~opened,
    }
    result = {}
    for name, mask in types.items():
        where = np.flatnonzero(mask).tolist()
        picked = sorted(random.Random(seed).sample(where, min(per_type, len(where))))
        result[name] = {"count": len(where), "examples": [{
            "id": rows[i]["id"], "question": rows[i]["question"], "gold": rows[i]["answers"][:3],
            "without_search": rows[i]["draft"]["answer"], "with_search": rows[i]["open"]["answer"],
            "titles": rows[i]["titles"],
        } for i in picked]}
    return result


def analyse(rows, config, timing=None):
    """rows: {split: [generation rows]}. Returns a JSON-serialisable results dict."""
    seed, price = config["seed"], config["search_price"]
    out = {s: outcomes(rows[s]) for s in rows}
    scores = policy_scores(rows, seed)
    test, test_out = rows["test"], out["test"]
    datasets = np.array([r["dataset"] for r in test])
    indices = bootstrap_indices(datasets, config["n_boot"], seed)
    n = len(test)

    def tuned(name, at_price):
        val = out["validation"]
        return tune_threshold(scores[name]["validation"], val["closed"]["accuracy"],
                              val["open"]["accuracy"], at_price)

    def evaluate(name, search):
        return summarise(test, test_out, search, name, timing, indices, ("always", "never"))

    thresholds = {name: tuned(name, price) for name in scores}
    decisions = {"never": np.zeros(n, bool), "always": np.ones(n, bool)}
    decisions.update({name: scores[name]["test"] > t for name, t in thresholds.items()})

    results = {
        "config": config,
        "n": {s: len(rows[s]) for s in rows},
        "thresholds": thresholds,
        "main": {name: evaluate(name, decisions[name]) for name in NAMES},
        "ablation": {name: evaluate(name, decisions[name]) for name in ABLATIONS},
        "timing": timing,
    }

    results["by_dataset"] = {}
    for dataset in sorted(set(datasets)):
        where = np.flatnonzero(datasets == dataset)
        part_rows = [test[i] for i in where]
        part_out = {k: {m: v[where] for m, v in d.items()} for k, d in test_out.items()}
        part_indices = bootstrap_indices(datasets[where], config["n_boot"], seed)
        results["by_dataset"][dataset] = {
            name: summarise(part_rows, part_out, decisions[name][where], name, timing,
                            part_indices, ("always", "never"))
            for name in NAMES}

    wrong, gain = test_out["closed"]["accuracy"] == 0, helped(test_out)
    few = indices[:1000]
    results["auroc"] = {name: {"closed_book_wrong": auroc_ci(scores[name]["test"], wrong, few),
                               "search_helps": auroc_ci(scores[name]["test"], gain, few)}
                        for name in scores}

    results["fixed_budget"] = {
        str(rate): {name: evaluate(name, scores[name]["test"]
                                   > threshold_for_rate(scores[name]["validation"], rate))
                    for name in scores}
        for rate in (0.25, 0.5, 0.75)}

    results["price_sensitivity"] = {
        str(p): {name: evaluate(name, scores[name]["test"] > tuned(name, p)) for name in scores}
        for p in config["search_price_grid"]}

    results["curves"] = {name: curve(scores[name]["test"], test_out)
                         for name in NAMES if name in scores}
    closed, opened = test_out["closed"]["accuracy"] > 0, test_out["open"]["accuracy"] > 0
    results["outcome_counts"] = {
        "both_right": int((closed & opened).sum()), "only_closed_right": int((closed & ~opened).sum()),
        "only_search_right": int((~closed & opened).sum()), "both_wrong": int((~closed & ~opened).sum())}
    results["oracle"] = {"accuracy": mean_ci(closed | opened, indices),
                         "search_rate": mean_ci(gain, indices)}
    results["failures"] = {name: failures(test, test_out, decisions[name], seed)
                           for name in ("combined", "router_question")}
    return results
