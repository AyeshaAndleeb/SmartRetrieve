import json

import numpy as np
import pytest

from smartretrieve import evaluate, plots, tables


def make_rows(n, seed):
    """Synthetic log where uncertainty is informative: unsure drafts are the wrong ones."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        knows = rng.random() < 0.5
        opened = "gold" if rng.random() < (0.9 if knows else 0.7) else "wrong"
        rows.append({
            "id": f"{seed}-{i}", "dataset": ["a", "b"][i % 2], "question": f"Who is person {i}?",
            "answers": ["gold"], "titles": ["T"], "retrieval_seconds": 0.5,
            "draft": {"answer": "gold" if knows else "wrong",
                      "mean_logprob": -0.1 - (not knows) * rng.random(),
                      "mean_entropy": 0.1 + (not knows) * rng.random(),
                      "prompt_tokens": 10, "new_tokens": 2},
            "samples": {"answers": ["gold" if knows or rng.random() < 0.3 else "other"] * 2,
                        "prompt_tokens": 10, "new_tokens": 4},
            "open": {"answer": opened, "prompt_tokens": 100, "new_tokens": 2}})
    return rows


CONFIG = {"name": "synthetic", "seed": 0, "search_price": 0.1, "search_price_grid": [0.05, 0.2],
          "n_boot": 200, "model": {"name": "none"}}
TIMING = {"draft": 1.0, "samples": 2.0, "open": 3.0}


@pytest.fixture(scope="module")
def rows():
    return {"train": make_rows(120, 1), "validation": make_rows(80, 2), "test": make_rows(100, 3)}


@pytest.fixture(scope="module")
def results(rows):
    return evaluate.analyse(rows, CONFIG, TIMING)


def test_baselines(rows, results):
    main = results["main"]
    out = evaluate.outcomes(rows["test"])
    assert main["never"]["searches"] == 0 and main["always"]["searches"] == 100
    assert main["never"]["accuracy"]["mean"] == out["closed"]["accuracy"].mean()
    assert main["always"]["accuracy"]["mean"] == out["open"]["accuracy"].mean()
    assert main["never"]["tokens"]["mean"] == 12 and main["always"]["tokens"]["mean"] == 102
    assert abs(main["always"]["accuracy_minus_random"]["mean"]) < 1e-12


def test_informative_signal_beats_random(results):
    assert results["main"]["token_prob"]["accuracy_minus_random"]["low"] > 0
    assert results["auroc"]["token_prob"]["closed_book_wrong"]["mean"] > 0.9


def test_thresholds_ignore_test_labels(rows, results):
    broken = {**rows, "test": [{**r, "answers": ["nothing matches"]} for r in rows["test"]]}
    assert evaluate.analyse(broken, CONFIG, None)["thresholds"] == results["thresholds"]


def test_auroc_and_ties():
    assert evaluate.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1
    assert evaluate.auroc([1, 1, 1, 1], [0, 0, 1, 1]) == 0.5
    assert np.isnan(evaluate.auroc([1, 2], [1, 1]))


def test_bootstrap_is_stratified_and_seeded():
    datasets = ["a"] * 30 + ["b"] * 10
    one, two = (evaluate.bootstrap_indices(datasets, 50, 7) for _ in range(2))
    assert (one == two).all() and one.shape == (50, 40)
    assert ((one >= 30).sum(axis=1) == 10).all()


def test_curve_ends_at_the_baselines(rows, results):
    c = results["curves"]["entropy"]
    assert abs(c["accuracy"][0] - results["main"]["never"]["accuracy"]["mean"]) < 1e-12
    assert abs(c["accuracy"][-1] - results["main"]["always"]["accuracy"]["mean"]) < 1e-12


def test_failure_types_partition_the_searched_wrong_cases(rows, results):
    counts = {k: v["count"] for k, v in results["failures"]["combined"].items()}
    searched = results["main"]["combined"]["searches"]
    assert counts["needless_search"] + counts["harmful_search"] + counts["search_did_not_help"] <= searched


def test_outputs_render(results, tmp_path):
    json.dumps(results)
    assert "Never search" in tables.all_tables(results)
    assert "Failure examples" in tables.failure_page(results)
    for function in (plots.accuracy_vs_cost, plots.routing_curves, plots.ablation):
        path = tmp_path / f"{function.__name__}.png"
        function(results, path)
        assert path.stat().st_size > 1000
